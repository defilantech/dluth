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

static __device__ __forceinline__ unsigned short l3_f32_to_bf16_rne(float v) {
    unsigned int u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (unsigned short)((u >> 16) | 0x0040u);
    }
    unsigned int lsb = (u >> 16) & 1u;
    return (unsigned short)((u + 0x7fffu + lsb) >> 16);
}

// Maps global expert id `eid` to local slab index `le`.
// - Bit 31 of `local_exp_start` == 0: contiguous `[local_exp_start, local_exp_start + local_exp_count)`.
// - Bit 31 of `local_exp_start` == 1: group-balanced interleaved (`e % world == rank`, `le = e / world`),
//   encoded as `0x80000000u | (rank << 16) | world`.
static __device__ __forceinline__ bool l3_expert_to_local(
    unsigned int eid,
    unsigned int local_exp_start,
    unsigned int local_exp_count,
    unsigned int& le
) {
    if ((local_exp_start & 0x80000000u) == 0u) {
        if (eid < local_exp_start || eid >= local_exp_start + local_exp_count) return false;
        le = eid - local_exp_start;
        return true;
    }
    unsigned int world = local_exp_start & 0xffffu;
    unsigned int rank = (local_exp_start >> 16) & 0x7fffu;
    if ((eid % world) != rank) return false;
    le = eid / world;
    return le < local_exp_count;
}

static __device__ __forceinline__ size_t l3_kv_row_bytes(
    unsigned int kv_lora_rank,
    unsigned int qk_rope_head_dim,
    unsigned int kv_mode
) {
    if (kv_mode == 0u) return (size_t)(kv_lora_rank + qk_rope_head_dim) * 4u;
    if (kv_mode == 1u) return (size_t)(kv_lora_rank + qk_rope_head_dim) * 2u;
    // Mode 2 (FP8): E4M3 `kv_lora_rank` bytes + BF16 `qk_rope_head_dim` + F32 scale, 16-byte aligned.
    size_t raw = (size_t)kv_lora_rank + (size_t)qk_rope_head_dim * 2u + 4u;
    return (raw + 15u) & ~(size_t)15u;
}

static __device__ __forceinline__ size_t l3_pk_row_bytes(unsigned int idim, unsigned int kv_mode) {
    if (kv_mode == 0u) return (size_t)idim * 4u;
    if (kv_mode == 1u) return (size_t)idim * 2u;
    size_t raw = (size_t)idim + 4u;
    return (raw + 15u) & ~(size_t)15u;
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
// Supports vocab-sharded embeddings (`vocab_start..vocab_start + vocab_count`): tokens owned by
// other ranks emit `0.0f` so a single AllReduce sums the exact full embedding.
extern "C" __global__ void l3_embed_lookup_batch(
    const unsigned short* __restrict__ embed,
    const unsigned int* __restrict__ token_ids,
    float* __restrict__ out,
    unsigned int hidden,
    unsigned int vocab_start,
    unsigned int vocab_count
) {
    unsigned int c = blockIdx.x * 256u + threadIdx.x;
    unsigned int b = blockIdx.y;
    if (c >= hidden) return;
    unsigned int tok = token_ids[b];
    if (tok >= vocab_start && tok < vocab_start + vocab_count) {
        out[(size_t)b * hidden + c] = l3_bf16_to_f32(embed[(size_t)(tok - vocab_start) * hidden + c]);
    } else {
        out[(size_t)b * hidden + c] = 0.0f;
    }
}

// Scatters visual token embeddings into `hidden[b, :]` wherever `vis_idx[b] != 0xFFFFFFFFu`.
// Grid: ((hidden + 255) / 256, batch, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_scatter_visual_embeds_batch(
    float* __restrict__ hidden,
    const float* __restrict__ vis_embeds,
    const unsigned int* __restrict__ vis_idx,
    unsigned int hidden_size
) {
    unsigned int c = blockIdx.x * 256u + threadIdx.x;
    unsigned int b = blockIdx.y;
    if (c >= hidden_size) return;
    unsigned int vi = vis_idx[b];
    if (vi == 0xffffffffu) return;
    hidden[(size_t)b * hidden_size + c] = vis_embeds[(size_t)vi * hidden_size + c];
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
// 512 threads per block: `j = tid & 127` (V column), `qtr = tid >> 7` (4 quarters of 32 K rows each).
// Full `#pragma unroll` keeps all 32 state floats per thread strictly in hardware registers (0-byte stack frame).
// Loads S[h] ONCE, steps through all `batch` tokens in registers, stores S[h] ONCE.
// Grid: (num_heads, 1, 1), Block: (512, 1, 1)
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
    float rms_norm_eps,
    float* __restrict__ state_snaps
) {
    constexpr unsigned int D = 128u;
    constexpr unsigned int QTR = 32u;
    unsigned int h = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int j = tid & 127u;
    unsigned int qtr = tid >> 7;
    unsigned int row0 = qtr * QTR;
    unsigned int total_dim = num_heads * D;

    __shared__ float sq[D];
    __shared__ float sk[D];
    __shared__ float sv[D];
    __shared__ float sdec[D];
    __shared__ float sg[D];
    __shared__ float spred_qtr[4][D];
    __shared__ float so_qtr[4][D];
    __shared__ float sw[D];
    __shared__ float sreduce[8];

    if (qtr == 0u) sw[j] = l3_bf16_to_f32(o_norm_bf16[j]);

    float* sh = state + (size_t)h * D * D;
    float s_reg[QTR];
    #pragma unroll
    for (unsigned int i = 0; i < QTR; ++i) {
        s_reg[i] = sh[(row0 + i) * D + j];
    }

    float a_exp = expf(a_log[h]);
    float dt_j = dt_bias[h * D + j];
    float q_scale = rsqrtf((float)D);
    __syncthreads();

    for (unsigned int t = 0; t < batch; ++t) {
        size_t base = (size_t)t * total_dim + (size_t)h * D;
        if (qtr == 0u) {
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

        if (qtr == 0u) {
            sq[j] *= sreduce[0];
            sk[j] *= sreduce[1];
        }
        float beta = sreduce[2];
        __syncthreads();

        // 1. Row-wise decay + partial prediction dot product.
        float p_pred = 0.0f;
        #pragma unroll
        for (unsigned int i = 0; i < QTR; ++i) {
            float val = s_reg[i] * sdec[row0 + i];
            s_reg[i] = val;
            p_pred = fmaf(sk[row0 + i], val, p_pred);
        }
        spred_qtr[qtr][j] = p_pred;
        __syncthreads();
        if (qtr == 0u) {
            float pred = (spred_qtr[0][j] + spred_qtr[1][j]) + (spred_qtr[2][j] + spred_qtr[3][j]);
            spred_qtr[0][j] = beta * (sv[j] - pred);
        }
        __syncthreads();

        // 2. Delta rule update + output dot product.
        float delta_j = spred_qtr[0][j];
        float p_o = 0.0f;
        #pragma unroll
        for (unsigned int i = 0; i < QTR; ++i) {
            float val = fmaf(sk[row0 + i], delta_j, s_reg[i]);
            s_reg[i] = val;
            p_o = fmaf(sq[row0 + i], val, p_o);
        }
        so_qtr[qtr][j] = p_o;
        __syncthreads();

        if (qtr == 0u) {
            float oj = (so_qtr[0][j] + so_qtr[1][j]) + (so_qtr[2][j] + so_qtr[3][j]);
            so_qtr[0][j] = oj;
            float osq = l3_warp_sum(oj * oj);
            if ((j & 31u) == 0u) sreduce[j >> 5] = osq;
        }
        __syncthreads();
        if (tid == 0u) {
            float ot = sreduce[0] + sreduce[1] + sreduce[2] + sreduce[3];
            sreduce[0] = rsqrtf(ot / (float)D + rms_norm_eps);
        }
        __syncthreads();
        if (qtr == 0u) {
            out[base + j] = (so_qtr[0][j] * sreduce[0] * sw[j]) * l3_sigmoid(sg[j]);
        }
        if (state_snaps != nullptr) {
            float* snap_h = state_snaps + ((size_t)t * num_heads + h) * (D * D);
            #pragma unroll
            for (unsigned int i = 0; i < QTR; ++i) {
                snap_h[(row0 + i) * D + j] = s_reg[i];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int i = 0; i < QTR; ++i) {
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
    float rms_norm_eps,
    float* __restrict__ state_snaps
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
        if (state_snaps != nullptr) {
            float* snap_h = state_snaps + ((size_t)t * num_heads + h) * (head_dim * head_dim);
            for (unsigned int i = 0; i < head_dim; ++i) {
                snap_h[i * head_dim + j] = s_reg[i];
            }
        }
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

static __device__ __forceinline__ unsigned int l3_mrope_coord(
    const unsigned int* rope_pos_3d,
    unsigned int t,
    unsigned int fallback_pos,
    unsigned int pair,
    unsigned int hw_len
) {
    if (rope_pos_3d == nullptr) return fallback_pos;
    const unsigned int* rp = rope_pos_3d + (size_t)t * 3u;
    if (pair < hw_len) return ((pair & 1u) == 0u) ? rp[1] : rp[2];
    return rp[0];
}

// Writes `kv_cache[pos + t] = [RMSNorm(kv_a[..kvlora]), RoPE_interleave(kv_a[kvlora..])]` in
// F32 (`kv_mode=0`), BF16 (`kv_mode=1`), or FP8 E4M3 latent + BF16 RoPE (`kv_mode=2`).
// When `rope_pos_3d != nullptr`, uses interleaved 3D video/image mRoPE (`hw_len = s_h + s_w`).
// Grid: (batch, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_csa_kv_norm_rope_cache_batch(
    const float* __restrict__ kv_a,
    const unsigned short* __restrict__ kv_a_norm_bf16,
    unsigned char* __restrict__ kv_cache,
    unsigned int pos,
    unsigned int rope_pos_base,
    const unsigned int* __restrict__ rope_pos_3d,
    unsigned int mrope_hw_len,
    unsigned int kv_lora_rank,
    unsigned int qk_rope_head_dim,
    float eps,
    float rope_theta,
    unsigned int kv_mode
) {
    __shared__ float warp_s[8];
    __shared__ float s_normed[512];
    unsigned int t = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int kv_stride = kv_lora_rank + qk_rope_head_dim;
    const float* src = kv_a + (size_t)t * kv_stride;
    unsigned char* dst_row = kv_cache + (size_t)(pos + t) * l3_kv_row_bytes(kv_lora_rank, qk_rope_head_dim, kv_mode);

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

    if (kv_mode == 0u) {
        float* dst = reinterpret_cast<float*>(dst_row);
        for (unsigned int i = tid; i < kv_lora_rank; i += 256u) {
            dst[i] = src[i] * inv * l3_bf16_to_f32(kv_a_norm_bf16[i]);
        }
        unsigned int half_rope = qk_rope_head_dim >> 1;
        if (tid < half_rope) {
            float e = src[kv_lora_rank + 2u * tid];
            float o = src[kv_lora_rank + 2u * tid + 1u];
            unsigned int rp = l3_mrope_coord(rope_pos_3d, t, rope_pos_base + t, tid, mrope_hw_len);
            l3_rope_pair(e, o, rp, tid, qk_rope_head_dim, rope_theta);
            dst[kv_lora_rank + 2u * tid] = e;
            dst[kv_lora_rank + 2u * tid + 1u] = o;
        }
    } else if (kv_mode == 1u) {
        unsigned short* dst = reinterpret_cast<unsigned short*>(dst_row);
        for (unsigned int i = tid; i < kv_lora_rank; i += 256u) {
            dst[i] = l3_f32_to_bf16_rne(src[i] * inv * l3_bf16_to_f32(kv_a_norm_bf16[i]));
        }
        unsigned int half_rope = qk_rope_head_dim >> 1;
        if (tid < half_rope) {
            float e = src[kv_lora_rank + 2u * tid];
            float o = src[kv_lora_rank + 2u * tid + 1u];
            unsigned int rp = l3_mrope_coord(rope_pos_3d, t, rope_pos_base + t, tid, mrope_hw_len);
            l3_rope_pair(e, o, rp, tid, qk_rope_head_dim, rope_theta);
            dst[kv_lora_rank + 2u * tid] = l3_f32_to_bf16_rne(e);
            dst[kv_lora_rank + 2u * tid + 1u] = l3_f32_to_bf16_rne(o);
        }
    } else {
        float amax = 0.0f;
        for (unsigned int i = tid; i < kv_lora_rank; i += 256u) {
            float v = src[i] * inv * l3_bf16_to_f32(kv_a_norm_bf16[i]);
            s_normed[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = l3_warp_max(amax);
        if ((tid & 31u) == 0u) warp_s[tid >> 5] = amax;
        __syncthreads();
        if (tid == 0u) {
            float m = 0.0f;
            for (int w = 0; w < 8; ++w) m = fmaxf(m, warp_s[w]);
            float sc = fmaxf(m / 448.0f, 1e-12f);
            warp_s[0] = sc;
            warp_s[1] = 1.0f / sc;
            *reinterpret_cast<float*>(dst_row + kv_lora_rank + qk_rope_head_dim * 2u) = sc;
        }
        __syncthreads();
        float inv_sc = warp_s[1];
        for (unsigned int i = tid; i < kv_lora_rank; i += 256u) {
            dst_row[i] = l3_f32_to_e4m3_u8(s_normed[i] * inv_sc);
        }
        unsigned int half_rope = qk_rope_head_dim >> 1;
        if (tid < half_rope) {
            float e = src[kv_lora_rank + 2u * tid];
            float o = src[kv_lora_rank + 2u * tid + 1u];
            unsigned int rp = l3_mrope_coord(rope_pos_3d, t, rope_pos_base + t, tid, mrope_hw_len);
            l3_rope_pair(e, o, rp, tid, qk_rope_head_dim, rope_theta);
            unsigned short* dst_r = reinterpret_cast<unsigned short*>(dst_row + kv_lora_rank);
            dst_r[2u * tid] = l3_f32_to_bf16_rne(e);
            dst_r[2u * tid + 1u] = l3_f32_to_bf16_rne(o);
        }
    }
}

// Absorbs `w_kc[h, nope, kvlora]` into `q_b[t, h, nope+rope]` and applies interleaved RoPE to `q_rot`,
// producing contiguous `q_abs_rot[t, h, kvlora + rope]`.
// Grid: (local_num_heads, batch, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_csa_q_absorb_rope_batch(
    const float* __restrict__ q_b,
    const unsigned short* __restrict__ w_kc_bf16,
    float* __restrict__ q_abs_rot,
    unsigned int rope_pos_base,
    const unsigned int* __restrict__ rope_pos_3d,
    unsigned int mrope_hw_len,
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
        unsigned int rp = l3_mrope_coord(rope_pos_3d, t, rope_pos_base + t, tid, mrope_hw_len);
        l3_rope_pair(e, o, rp, tid, qk_rope_head_dim, rope_theta);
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
    unsigned int* __restrict__ raw_rope0,
    unsigned int* __restrict__ raw_count_ptr,
    unsigned char* __restrict__ pooled_keys,
    unsigned int pos,
    unsigned int rope_pos_base,
    const unsigned int* __restrict__ rope_pos_3d,
    unsigned int mrope_hw_len,
    unsigned int batch,
    unsigned int ratio,
    unsigned int idim,
    unsigned int rotary_dim,
    float eps,
    float rope_theta,
    unsigned int kv_mode
) {
    unsigned int d = threadIdx.x;
    __shared__ float spooled[128];
    __shared__ float sstats[2];

    unsigned int raw_count = raw_count_ptr[0];
    unsigned int p0 = raw_pos0[0];
    unsigned int r0_0 = raw_rope0[0];
    unsigned int r0_1 = raw_rope0[1];
    unsigned int r0_2 = raw_rope0[2];

    for (unsigned int t = 0; t < batch; ++t) {
        if (raw_count == 0u) {
            p0 = pos + t;
            if (rope_pos_3d != nullptr) {
                r0_0 = rope_pos_3d[(size_t)t * 3u + 0u];
                r0_1 = rope_pos_3d[(size_t)t * 3u + 1u];
                r0_2 = rope_pos_3d[(size_t)t * 3u + 2u];
            } else {
                unsigned int rp = rope_pos_base + t;
                r0_0 = rp; r0_1 = rp; r0_2 = rp;
            }
        }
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
                unsigned int rp = (d < mrope_hw_len) ? (((d & 1u) == 0u) ? r0_1 : r0_2) : r0_0;
                l3_rope_pair(e, o, rp, d, rotary_dim, rope_theta);
                spooled[2u * d] = e;
                spooled[2u * d + 1u] = o;
            }
            __syncthreads();

            unsigned int blk_idx = p0 / ratio;
            unsigned char* pk_row = pooled_keys + (size_t)blk_idx * l3_pk_row_bytes(idim, kv_mode);
            if (kv_mode == 0u) {
                if (d < idim) reinterpret_cast<float*>(pk_row)[d] = spooled[d];
            } else if (kv_mode == 1u) {
                if (d < idim) reinterpret_cast<unsigned short*>(pk_row)[d] = l3_f32_to_bf16_rne(spooled[d]);
            } else {
                if (d == 0u) {
                    float m = 0.0f;
                    for (unsigned int i = 0u; i < idim; ++i) m = fmaxf(m, fabsf(spooled[i]));
                    float sc = fmaxf(m / 448.0f, 1e-12f);
                    sstats[0] = 1.0f / sc;
                    *reinterpret_cast<float*>(pk_row + idim) = sc;
                }
                __syncthreads();
                if (d < idim) pk_row[d] = l3_f32_to_e4m3_u8(spooled[d] * sstats[0]);
            }
            raw_count = 0u;
            __syncthreads();
        }
    }
    if (d == 0u) {
        raw_count_ptr[0] = raw_count;
        raw_pos0[0] = p0;
        raw_rope0[0] = r0_0;
        raw_rope0[1] = r0_1;
        raw_rope0[2] = r0_2;
    }
}

// Applies leading-`rotary_dim` interleaved RoPE in place to `iq[batch, index_n_heads, index_head_dim]`.
// Grid: (index_n_heads, batch, 1), Block: (64, 1, 1)
extern "C" __global__ void l3_csa_iq_rope_batch(
    float* __restrict__ iq,
    unsigned int rope_pos_base,
    const unsigned int* __restrict__ rope_pos_3d,
    unsigned int mrope_hw_len,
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
    unsigned int rp = l3_mrope_coord(rope_pos_3d, t, rope_pos_base + t, pair, mrope_hw_len);
    l3_rope_pair(e, o, rp, pair, rotary_dim, rope_theta);
    row[2u * pair] = e;
    row[2u * pair + 1u] = o;
}

// Scores every complete pooled block `b in 0..max_complete_blocks` for each token `t in 0..batch`:
// `block_scores[t, b] = sum_{h} relu(dot(iq[t, h], pooled_keys[b])) * iw[t, h]`.
// Grid: ((max_blocks + 3) / 4, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_csa_indexer_score_blocks_batch(
    const float* __restrict__ iq,
    const float* __restrict__ iw,
    const unsigned char* __restrict__ pooled_keys,
    float* __restrict__ block_scores,
    unsigned int pos,
    unsigned int ratio,
    unsigned int max_blocks,
    unsigned int index_n_heads,
    unsigned int idim,
    unsigned int kv_mode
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

    const unsigned char* kb_row = pooled_keys + (size_t)blk * l3_pk_row_bytes(idim, kv_mode);
    const float* iqt = iq + (size_t)t * index_n_heads * idim;
    const float* iwt = iw + (size_t)t * index_n_heads;

    float total = 0.0f;
    if (idim == 128u) {
        float k0, k1, k2, k3;
        if (kv_mode == 0u) {
            const float* kb = reinterpret_cast<const float*>(kb_row);
            k0 = kb[lane]; k1 = kb[lane + 32u]; k2 = kb[lane + 64u]; k3 = kb[lane + 96u];
        } else if (kv_mode == 1u) {
            const unsigned short* kb = reinterpret_cast<const unsigned short*>(kb_row);
            k0 = l3_bf16_to_f32(kb[lane]);
            k1 = l3_bf16_to_f32(kb[lane + 32u]);
            k2 = l3_bf16_to_f32(kb[lane + 64u]);
            k3 = l3_bf16_to_f32(kb[lane + 96u]);
        } else {
            float sc = *reinterpret_cast<const float*>(kb_row + 128u);
            k0 = l3_e4m3_to_f32(kb_row[lane]) * sc;
            k1 = l3_e4m3_to_f32(kb_row[lane + 32u]) * sc;
            k2 = l3_e4m3_to_f32(kb_row[lane + 64u]) * sc;
            k3 = l3_e4m3_to_f32(kb_row[lane + 96u]) * sc;
        }
        for (unsigned int ih = 0; ih < index_n_heads; ++ih) {
            const float* qh = iqt + (size_t)ih * 128u;
            float dot = fmaf(qh[lane], k0, 0.0f);
            dot = fmaf(qh[lane + 32u], k1, dot);
            dot = fmaf(qh[lane + 64u], k2, dot);
            dot = fmaf(qh[lane + 96u], k3, dot);
            dot = l3_warp_sum(dot);
            if (lane == 0u && dot > 0.0f) {
                total = fmaf(dot, iwt[ih], total);
            }
        }
    } else {
        float pk_sc = (kv_mode == 2u) ? *reinterpret_cast<const float*>(kb_row + idim) : 1.0f;
        for (unsigned int ih = 0; ih < index_n_heads; ++ih) {
            const float* qh = iqt + (size_t)ih * idim;
            float dot = 0.0f;
            for (unsigned int d = lane; d < idim; d += 32u) {
                float kv = (kv_mode == 0u)
                    ? reinterpret_cast<const float*>(kb_row)[d]
                    : ((kv_mode == 1u)
                        ? l3_bf16_to_f32(reinterpret_cast<const unsigned short*>(kb_row)[d])
                        : (l3_e4m3_to_f32(kb_row[d]) * pk_sc));
                dot = fmaf(qh[d], kv, dot);
            }
            dot = l3_warp_sum(dot);
            if (lane == 0u && dot > 0.0f) {
                total = fmaf(dot, iwt[ih], total);
            }
        }
    }
    if (lane == 0u) {
        block_scores[(size_t)t * max_blocks + blk] = total;
    }
}

__device__ __forceinline__ unsigned int l3_f32_to_ordered(float v) {
    unsigned int u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Selects top-`budget` complete blocks for each token `t` via 4-pass 256-bucket IEEE-754 radix
// selection and expands them + trailing incomplete tokens into `selected_tokens[t, 0..selected_counts[t]]`
// in strictly ascending token order (ties broken toward lower block index).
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

    __shared__ unsigned int hist[256];
    __shared__ unsigned int s_prefix_val;
    __shared__ unsigned int s_remaining;
    __shared__ unsigned int s_warp_eq[8];
    __shared__ unsigned int s_warp_take[8];

    const float* sc = block_scores + (size_t)t * max_blocks;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int lane_mask_lt = (1u << lane) - 1u;

    if (tid == 0u) {
        s_prefix_val = 0u;
        s_remaining = budget;
    }
    __syncthreads();

    unsigned int prefix_mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        unsigned int prefix_val = s_prefix_val;
        hist[tid] = 0u;
        __syncthreads();

        for (unsigned int b = tid; b < complete; b += 256u) {
            unsigned int u = l3_f32_to_ordered(sc[b]);
            if ((u & prefix_mask) == prefix_val) {
                atomicAdd(&hist[(u >> shift) & 255u], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            unsigned int rem = s_remaining;
            unsigned int acc = 0u;
            unsigned int chosen_bkt = 0u;
            for (int k = 255; k >= 0; --k) {
                unsigned int c = hist[k];
                if (acc + c >= rem) {
                    chosen_bkt = (unsigned int)k;
                    s_remaining = rem - acc;
                    break;
                }
                acc += c;
            }
            s_prefix_val = prefix_val | (chosen_bkt << shift);
        }
        prefix_mask |= (0xFFu << shift);
        __syncthreads();
    }

    unsigned int thresh_u = s_prefix_val;
    unsigned int eq_quota = s_remaining;
    unsigned int eq_taken = 0u;
    unsigned int write_pos = 0u;

    for (unsigned int b0 = 0u; b0 < complete; b0 += 256u) {
        unsigned int b = b0 + tid;
        bool in_range = (b < complete);
        unsigned int u = in_range ? l3_f32_to_ordered(sc[b]) : 0u;
        bool is_gt = in_range && (u > thresh_u);
        bool is_eq = in_range && (u == thresh_u);

        unsigned int eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        unsigned int eq_in_warp = __popc(eq_ballot & lane_mask_lt);
        if (lane == 0u) s_warp_eq[warp] = __popc(eq_ballot);
        __syncthreads();

        unsigned int eq_before_warp = 0u;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; ++w) {
            if (w < warp) eq_before_warp += s_warp_eq[w];
        }
        unsigned int chunk_eq_total = 0u;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; ++w) chunk_eq_total += s_warp_eq[w];

        bool take = is_gt || (is_eq && (eq_taken + eq_before_warp + eq_in_warp < eq_quota));

        unsigned int take_ballot = __ballot_sync(0xffffffffu, take);
        unsigned int take_in_warp = __popc(take_ballot & lane_mask_lt);
        if (lane == 0u) s_warp_take[warp] = __popc(take_ballot);
        __syncthreads();

        unsigned int take_before_warp = 0u;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; ++w) {
            if (w < warp) take_before_warp += s_warp_take[w];
        }
        unsigned int chunk_take_total = 0u;
        #pragma unroll
        for (unsigned int w = 0u; w < 8u; ++w) chunk_take_total += s_warp_take[w];

        if (take) {
            unsigned int out_blk_idx = write_pos + take_before_warp + take_in_warp;
            unsigned int base_out = out_blk_idx * ratio;
            unsigned int base_tok = b * ratio;
            for (unsigned int r = 0u; r < ratio; ++r) {
                out_tok[base_out + r] = base_tok + r;
            }
        }
        eq_taken += chunk_eq_total;
        write_pos += chunk_take_total;
        __syncthreads();
    }

    unsigned int kept_blk_toks = budget * ratio;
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
    const unsigned char* __restrict__ kv_cache,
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
    float scale,
    unsigned int kv_mode
) {
    unsigned int h = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int kv_stride = kv_lora_rank + qk_rope_head_dim;
    size_t kv_rb = l3_kv_row_bytes(kv_lora_rank, qk_rope_head_dim, kv_mode);

    const float* qh = q_abs_rot + ((size_t)t * local_num_heads + h) * kv_stride;
    unsigned int n_tok = use_sparse ? selected_counts[t] : (pos + t + 1u);
    const unsigned int* sel = use_sparse ? (selected_tokens + (size_t)t * max_selected) : nullptr;

    __shared__ float sq[576];   // kv_lora_rank (<=512) + qk_rope_head_dim (<=64)
    __shared__ float skv[576];
    __shared__ float sctx[512]; // kv_lora_rank (<=512)
    __shared__ float sdot[4];

    for (unsigned int i = tid; i < kv_stride; i += 128u) sq[i] = qh[i];
    for (unsigned int r = tid; r < kv_lora_rank; r += 128u) sctx[r] = 0.0f;
    __syncthreads();

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (unsigned int idx = 0; idx < n_tok; ++idx) {
        unsigned int tok_pos = use_sparse ? sel[idx] : idx;
        const unsigned char* krow = kv_cache + (size_t)tok_pos * kv_rb;
        float ksc = (kv_mode == 2u) ? *reinterpret_cast<const float*>(krow + kv_lora_rank + qk_rope_head_dim * 2u) : 1.0f;

        float partial = 0.0f;
        for (unsigned int i = tid; i < kv_stride; i += 128u) {
            float kv;
            if (kv_mode == 0u) {
                kv = reinterpret_cast<const float*>(krow)[i];
            } else if (kv_mode == 1u) {
                kv = l3_bf16_to_f32(reinterpret_cast<const unsigned short*>(krow)[i]);
            } else if (i < kv_lora_rank) {
                kv = l3_e4m3_to_f32(krow[i]) * ksc;
            } else {
                kv = l3_bf16_to_f32(reinterpret_cast<const unsigned short*>(krow + kv_lora_rank)[i - kv_lora_rank]);
            }
            skv[i] = kv;
            partial = fmaf(sq[i], kv, partial);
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
            sctx[r] = fmaf(w, skv[r], sctx[r] * alpha);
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
    unsigned int le = 0u;
    if (!l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) return;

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
        unsigned int le = 0u;
        if (!l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) continue;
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
    unsigned int le = 0u;
    if (!l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) return;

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
        unsigned int le = 0u;
        if (!l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) continue;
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
    unsigned int le = 0u;
    if (!l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) return;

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
        unsigned int le = 0u;
        if (!l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) continue;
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
    unsigned int le = 0u;
    if (!l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) return;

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
        unsigned int le = 0u;
        if (!l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) continue;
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

// Quantizes a `[rows, cols]` 2D BF16 matrix to ModelOpt NVFP4 (`block=16`, E4M3 scales + `factor_ptr[0]`).
// Used on-load for DSpark routed MoE experts (cuts DSpark VRAM by ~3x and accelerates drafting).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_quant_bf16_nvfp4_factor(
    const unsigned short* __restrict__ w,
    float* __restrict__ out_factor,
    unsigned int rows,
    unsigned int cols
) {
    __shared__ float warp_m[8];
    unsigned int tid = threadIdx.x;
    size_t total = (size_t)rows * cols;
    float local_max = 0.0f;

    for (size_t idx = tid; idx < total; idx += 256u) {
        float v = fabsf(l3_bf16_to_f32(w[idx]));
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

// Grid: ((rows * (cols / 16) + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_quant_bf16_to_nvfp4(
    const unsigned short* __restrict__ w,
    const float* __restrict__ factor_ptr,
    unsigned char* __restrict__ out_codes,
    unsigned char* __restrict__ out_scales,
    unsigned int rows,
    unsigned int cols
) {
    unsigned int bpr = cols >> 4;
    unsigned int blk_global = blockIdx.x * 256u + threadIdx.x;
    if (blk_global >= rows * bpr) return;

    unsigned int r = blk_global / bpr;
    unsigned int b = blk_global - r * bpr;
    const unsigned short* src = w + (size_t)r * cols + b * 16u;

    float vals[16];
    float b_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = l3_bf16_to_f32(src[i]);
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

// 2-row-per-warp tiled BF16 GEMM processing up to 8 tokens per weight load (`cols % 8 == 0`).
// Shares each `x` load across 2 output rows for full LPDDR5X bandwidth during speculative verify
// and prefill (`router`, `lm_head`, CSA projections, DSpark) while staying bit-exact FP32.
// Grid: ((rows + 7) / 8, (batch + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_bf16_gemm_tile8(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= rows) return;
    unsigned int r1 = r0 + 1u;
    bool has1 = r1 < rows;

    unsigned int b0 = blockIdx.y * 8u;
    unsigned int bn = batch - b0;
    if (bn > 8u) bn = 8u;

    const uint4* wv0 = reinterpret_cast<const uint4*>(w + (size_t)r0 * cols);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w + (size_t)(has1 ? r1 : r0) * cols);
    unsigned int n8 = cols >> 3;
    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int i = lane; i < n8; i += 32u) {
        uint4 wb0 = __ldg(&wv0[i]);
        uint4 wb1 = __ldg(&wv1[i]);
        float u0 = l3_bf16_to_f32((unsigned short)(wb0.x & 0xffffu));
        float u1 = l3_bf16_to_f32((unsigned short)(wb0.x >> 16));
        float u2 = l3_bf16_to_f32((unsigned short)(wb0.y & 0xffffu));
        float u3 = l3_bf16_to_f32((unsigned short)(wb0.y >> 16));
        float u4 = l3_bf16_to_f32((unsigned short)(wb0.z & 0xffffu));
        float u5 = l3_bf16_to_f32((unsigned short)(wb0.z >> 16));
        float u6 = l3_bf16_to_f32((unsigned short)(wb0.w & 0xffffu));
        float u7 = l3_bf16_to_f32((unsigned short)(wb0.w >> 16));

        float v0 = l3_bf16_to_f32((unsigned short)(wb1.x & 0xffffu));
        float v1 = l3_bf16_to_f32((unsigned short)(wb1.x >> 16));
        float v2 = l3_bf16_to_f32((unsigned short)(wb1.y & 0xffffu));
        float v3 = l3_bf16_to_f32((unsigned short)(wb1.y >> 16));
        float v4 = l3_bf16_to_f32((unsigned short)(wb1.z & 0xffffu));
        float v5 = l3_bf16_to_f32((unsigned short)(wb1.z >> 16));
        float v6 = l3_bf16_to_f32((unsigned short)(wb1.w & 0xffffu));
        float v7 = l3_bf16_to_f32((unsigned short)(wb1.w >> 16));

        #pragma unroll
        for (unsigned int t = 0; t < 8u; ++t) {
            if (t < bn) {
                const float4* xv = reinterpret_cast<const float4*>(x + (size_t)(b0 + t) * cols);
                float4 x0 = __ldg(&xv[i * 2u]);
                float4 x1 = __ldg(&xv[i * 2u + 1u]);
                float s0 = a0[t];
                s0 = fmaf(u0, x0.x, s0); s0 = fmaf(u1, x0.y, s0);
                s0 = fmaf(u2, x0.z, s0); s0 = fmaf(u3, x0.w, s0);
                s0 = fmaf(u4, x1.x, s0); s0 = fmaf(u5, x1.y, s0);
                s0 = fmaf(u6, x1.z, s0); s0 = fmaf(u7, x1.w, s0);
                a0[t] = s0;

                float s1 = a1[t];
                s1 = fmaf(v0, x0.x, s1); s1 = fmaf(v1, x0.y, s1);
                s1 = fmaf(v2, x0.z, s1); s1 = fmaf(v3, x0.w, s1);
                s1 = fmaf(v4, x1.x, s1); s1 = fmaf(v5, x1.y, s1);
                s1 = fmaf(v6, x1.z, s1); s1 = fmaf(v7, x1.w, s1);
                a1[t] = s1;
            }
        }
    }

    #pragma unroll
    for (unsigned int t = 0; t < 8u; ++t) {
        if (t < bn) {
            float s0 = l3_warp_sum(a0[t]);
            float s1 = l3_warp_sum(a1[t]);
            if (lane == 0u) {
                out[(size_t)(b0 + t) * rows + r0] = s0;
                if (has1) out[(size_t)(b0 + t) * rows + r1] = s1;
            }
        }
    }
}

// Element-wise clamped SwiGLU `gate_and_out[i] = clamp(silu(gate[i]), limit) * clamp(up[i], +-limit)`
// used after Tensor Core `l3_fp8_b128_tc_gemm` gate and up projections during prefill.
// Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_swiglu_clamp_inplace(
    float* __restrict__ gate_and_out,
    const float* __restrict__ up,
    unsigned int n,
    float limit
) {
    unsigned int i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    float g = l3_silu(gate_and_out[i]);
    float u = up[i];
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fmaxf(-limit, fminf(limit, u));
    }
    gate_and_out[i] = g * u;
}

// Fused residual add + RMSNorm: `hidden[b, i] += src[b, i]` and `normed[b, i] = rmsnorm(hidden[b], w)`.
// Eliminates one full global memory read/write pass and one kernel launch per sub-layer.
// Grid: (batch, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_add_residual_rmsnorm_batch(
    float* __restrict__ hidden,
    const float* __restrict__ src,
    const unsigned short* __restrict__ w_bf16,
    float* __restrict__ normed,
    unsigned int dim,
    float eps
) {
    __shared__ float warp_s[8];
    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    float* hrow = hidden + (size_t)b * dim;
    const float* srow = src + (size_t)b * dim;
    float* nrow = normed + (size_t)b * dim;

    float ss = 0.0f;
    for (unsigned int i = tid; i < dim; i += 256u) {
        float v = hrow[i] + srow[i];
        hrow[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = l3_warp_sum(ss);
    if ((tid & 31u) == 0u) warp_s[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_s[w];
        warp_s[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = warp_s[0];
    for (unsigned int i = tid; i < dim; i += 256u) {
        nrow[i] = hrow[i] * inv * l3_bf16_to_f32(w_bf16[i]);
    }
}

// Fused depthwise Conv1D + SiLU across Q, K, and V simultaneously (3x fewer launches per KDA layer).
// Grid: ((channels + 255) / 256, 3, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_kda_conv1d_silu_qkv_batch(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const unsigned short* __restrict__ qw_bf16,
    const unsigned short* __restrict__ kw_bf16,
    const unsigned short* __restrict__ vw_bf16,
    float* __restrict__ q_state,
    float* __restrict__ k_state,
    float* __restrict__ v_state,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    unsigned int batch,
    unsigned int channels,
    unsigned int ksz,
    float* __restrict__ state_snaps
) {
    unsigned int c = blockIdx.x * 256u + threadIdx.x;
    if (c >= channels) return;
    unsigned int which = blockIdx.y;
    const float* x = (which == 0u) ? q_in : ((which == 1u) ? k_in : v_in);
    const unsigned short* w_bf16 = (which == 0u) ? qw_bf16 : ((which == 1u) ? kw_bf16 : vw_bf16);
    float* state = (which == 0u) ? q_state : ((which == 1u) ? k_state : v_state);
    float* out = (which == 0u) ? q_out : ((which == 1u) ? k_out : v_out);

    unsigned int hist = ksz - 1u;
    float w0 = l3_bf16_to_f32(w_bf16[(size_t)c * ksz + 0u]);
    float w1 = (ksz > 1u) ? l3_bf16_to_f32(w_bf16[(size_t)c * ksz + 1u]) : 0.0f;
    float w2 = (ksz > 2u) ? l3_bf16_to_f32(w_bf16[(size_t)c * ksz + 2u]) : 0.0f;
    float w3 = (ksz > 3u) ? l3_bf16_to_f32(w_bf16[(size_t)c * ksz + 3u]) : 0.0f;

    float s0 = (hist > 0u) ? state[(size_t)c * hist + 0u] : 0.0f;
    float s1 = (hist > 1u) ? state[(size_t)c * hist + 1u] : 0.0f;
    float s2 = (hist > 2u) ? state[(size_t)c * hist + 2u] : 0.0f;

    for (unsigned int t = 0; t < batch; ++t) {
        float xt = x[(size_t)t * channels + c];
        float acc;
        if (ksz == 4u) {
            acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3)));
            s0 = s1;
            s1 = s2;
            s2 = xt;
        } else {
            acc = xt * l3_bf16_to_f32(w_bf16[(size_t)c * ksz + hist]);
            for (unsigned int j = 0; j < hist; ++j) {
                float sv = (j == 0u) ? s0 : ((j == 1u) ? s1 : s2);
                acc = fmaf(sv, l3_bf16_to_f32(w_bf16[(size_t)c * ksz + j]), acc);
            }
            if (hist == 1u) s0 = xt;
            else if (hist == 2u) { s0 = s1; s1 = xt; }
        }
        out[(size_t)t * channels + c] = l3_silu(acc);
        if (state_snaps != nullptr) {
            float* dst_s = state_snaps + (((size_t)which * batch + t) * channels + c) * hist;
            if (hist > 0u) dst_s[0] = s0;
            if (hist > 1u) dst_s[1] = s1;
            if (hist > 2u) dst_s[2] = s2;
        }
    }
    if (hist > 0u) state[(size_t)c * hist + 0u] = s0;
    if (hist > 1u) state[(size_t)c * hist + 1u] = s1;
    if (hist > 2u) state[(size_t)c * hist + 2u] = s2;
}

// ============================================================================
// 8. Official Ling-3.3-flash-dspark (MLA + MoE + Vanilla Markov + SWA-2048)
// ============================================================================

// Copies `[batch, hidden]` from target `hidden` into concatenated `[batch, n_slots * hidden]` at `slot`.
// Grid: ((batch * hidden + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_dspark_copy_target_hidden(
    const float* __restrict__ hidden,
    float* __restrict__ dst_concat,
    unsigned int batch,
    unsigned int hidden_size,
    unsigned int n_slots,
    unsigned int slot
) {
    unsigned int idx = blockIdx.x * 256u + threadIdx.x;
    unsigned int total = batch * hidden_size;
    if (idx >= total) return;
    unsigned int b = idx / hidden_size;
    unsigned int h = idx - b * hidden_size;
    dst_concat[((size_t)b * n_slots + slot) * hidden_size + h] = hidden[idx];
}

// RMSNorm on `kva[b, :kvlora]` + interleaved RoPE on `kva[b, kvlora:]`, writing into
// either an SWA ring buffer (`swa_window > 0`, slot `(start_pos + b) % swa_window`)
// or a flat `[batch, kvlora + rope]` buffer (`swa_window == 0`, slot `b`).
// Grid: (batch, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_dspark_kv_norm_rope_swa_batch(
    const float* __restrict__ kva,
    const unsigned short* __restrict__ kv_norm_w,
    float* __restrict__ kv_dst,
    unsigned int start_pos,
    unsigned int kvlora,
    unsigned int rope_dim,
    unsigned int swa_window,
    float eps,
    float rope_theta
) {
    __shared__ float warp_s[8];
    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int kv_stride = kvlora + rope_dim;
    const float* src = kva + (size_t)b * kv_stride;
    unsigned int pos = start_pos + b;
    unsigned int dst_slot = (swa_window > 0u) ? (pos % swa_window) : b;
    float* dst = kv_dst + (size_t)dst_slot * kv_stride;

    float sq = 0.0f;
    for (unsigned int i = tid; i < kvlora; i += 256u) {
        float v = src[i];
        sq = fmaf(v, v, sq);
    }
    sq = l3_warp_sum(sq);
    if ((tid & 31u) == 0u) warp_s[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_s[w];
        warp_s[0] = rsqrtf(total / (float)kvlora + eps);
    }
    __syncthreads();
    float inv = warp_s[0];
    for (unsigned int i = tid; i < kvlora; i += 256u) {
        dst[i] = src[i] * inv * l3_bf16_to_f32(kv_norm_w[i]);
    }

    unsigned int half = rope_dim >> 1;
    if (tid < half) {
        float even = src[kvlora + 2u * tid];
        float odd = src[kvlora + 2u * tid + 1u];
        l3_rope_pair(even, odd, pos, tid, rope_dim, rope_theta);
        dst[kvlora + 2u * tid] = even;
        dst[kvlora + 2u * tid + 1u] = odd;
    }
}

// Bidirectional SWA absorbed MLA + head-wise sigmoid gate for a DSpark draft block.
// Attends over `n_ctx = min(ctx_pos, swa_window)` ring-buffer slots plus `block` draft KV slots.
// Grid: (local_nh, block, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_dspark_mla_attn_gate_batch(
    const float* __restrict__ q_abs_rot,
    const float* __restrict__ swa_kv_cache,
    const float* __restrict__ draft_kv,
    const unsigned short* __restrict__ w_vc,
    const float* __restrict__ g_head,
    float* __restrict__ out,
    unsigned int ctx_pos,
    unsigned int swa_window,
    unsigned int block_len,
    unsigned int local_nh,
    unsigned int kvlora,
    unsigned int rope_dim,
    unsigned int v_dim,
    float scale
) {
    unsigned int hi = blockIdx.x;
    unsigned int b = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int kv_stride = kvlora + rope_dim;
    unsigned int n_ctx = (ctx_pos < swa_window) ? ctx_pos : swa_window;
    unsigned int win_start = ctx_pos - n_ctx;
    unsigned int total_kv = n_ctx + block_len;

    const float* q = q_abs_rot + ((size_t)b * local_nh + hi) * kv_stride;
    __shared__ float sm_q[576];
    __shared__ float sm_ctx[512];
    __shared__ float sm_dot[4];

    for (unsigned int i = tid; i < kv_stride; i += 128u) sm_q[i] = q[i];
    for (unsigned int i = tid; i < kvlora; i += 128u) sm_ctx[i] = 0.0f;
    __syncthreads();

    // Single-pass online softmax across all `n_ctx + block_len` KV entries.
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    for (unsigned int k = 0; k < total_kv; ++k) {
        const float* kv_row = (k < n_ctx)
            ? (swa_kv_cache + (size_t)((win_start + k) % swa_window) * kv_stride)
            : (draft_kv + (size_t)(k - n_ctx) * kv_stride);
        float p_dot = 0.0f;
        for (unsigned int i = tid; i < kv_stride; i += 128u) p_dot = fmaf(sm_q[i], kv_row[i], p_dot);
        p_dot = l3_warp_sum(p_dot);
        if ((tid & 31u) == 0u) sm_dot[tid >> 5] = p_dot;
        __syncthreads();
        if (tid == 0u) sm_dot[0] = (sm_dot[0] + sm_dot[1] + sm_dot[2] + sm_dot[3]) * scale;
        __syncthreads();

        float sc = sm_dot[0];
        float new_max = fmaxf(m_max, sc);
        float alpha = (k == 0u) ? 0.0f : expf(m_max - new_max);
        float w = expf(sc - new_max);
        l_sum = l_sum * alpha + w;
        m_max = new_max;
        for (unsigned int i = tid; i < kvlora; i += 128u) {
            sm_ctx[i] = fmaf(w, kv_row[i], sm_ctx[i] * alpha);
        }
        __syncthreads();
    }

    float gate = l3_sigmoid(g_head[(size_t)b * local_nh + hi]);
    float factor = gate / l_sum;
    for (unsigned int i = tid; i < kvlora; i += 128u) {
        sm_ctx[i] *= factor;
    }
    __syncthreads();

    // Absorb `w_vc[hi, kvlora, v_dim]` -> `out[b, hi, v_dim]`.
    const unsigned short* wvc_h = w_vc + (size_t)hi * kvlora * v_dim;
    float* o_row = out + ((size_t)b * local_nh + hi) * v_dim;
    for (unsigned int d = tid; d < v_dim; d += 128u) {
        float acc = 0.0f;
        for (unsigned int r = 0; r < kvlora; ++r) {
            acc = fmaf(sm_ctx[r], l3_bf16_to_f32(wvc_h[(size_t)r * v_dim + d]), acc);
        }
        o_row[d] = acc;
    }
}

// Adds Vanilla Markov bigram bias `markov_w2_local @ markov_w1[prev_tok]` onto `base_logits`
// into `out_logits[0..vocab_local]` for one DSpark draft step.
// Grid: ((vocab_local + 3) / 4, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_dspark_markov_bias_add(
    const float* __restrict__ base_logits,
    const unsigned short* __restrict__ markov_w1,
    const unsigned short* __restrict__ markov_w2_local,
    float* __restrict__ out_logits,
    unsigned int prev_tok,
    unsigned int vocab_local,
    unsigned int markov_rank
) {
    __shared__ float sm_me[512];
    for (unsigned int i = threadIdx.x; i < markov_rank; i += 128u) {
        sm_me[i] = l3_bf16_to_f32(markov_w1[(size_t)prev_tok * markov_rank + i]);
    }
    __syncthreads();

    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    if (r >= vocab_local) return;

    const unsigned short* w2row = markov_w2_local + (size_t)r * markov_rank;
    float acc = 0.0f;
    for (unsigned int i = lane; i < markov_rank; i += 32u) {
        acc = fmaf(l3_bf16_to_f32(__ldg(&w2row[i])), sm_me[i], acc);
    }
    acc = l3_warp_sum(acc);
    if (lane == 0u) {
        out_logits[r] = base_logits[r] + acc;
    }
}

// Device-to-device float copy for O(1) speculative verify state commit.
// Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_copy_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// Device-to-device raw 32-bit word copy for GPU-resident CSA verify checkpoints.
// Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_copy_u32(
    const unsigned int* __restrict__ src,
    unsigned int* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// Fused BF16 residual add + RMSNorm: `hidden[b, i] += bf16(src_bf16[b, i])` and `normed[b, i] = rmsnorm(hidden[b], w)`.
// Grid: (batch, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_add_residual_bf16_rmsnorm_batch(
    float* __restrict__ hidden,
    const unsigned short* __restrict__ src_bf16,
    const unsigned short* __restrict__ w_bf16,
    float* __restrict__ normed,
    unsigned int dim,
    float eps
) {
    __shared__ float warp_s[8];
    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    float* hrow = hidden + (size_t)b * dim;
    const unsigned short* srow = src_bf16 + (size_t)b * dim;
    float* nrow = normed + (size_t)b * dim;

    float ss = 0.0f;
    for (unsigned int i = tid; i < dim; i += 256u) {
        float v = hrow[i] + l3_bf16_to_f32(srow[i]);
        hrow[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = l3_warp_sum(ss);
    if ((tid & 31u) == 0u) warp_s[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_s[w];
        warp_s[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = warp_s[0];
    for (unsigned int i = tid; i < dim; i += 256u) {
        nrow[i] = hrow[i] * inv * l3_bf16_to_f32(w_bf16[i]);
    }
}

// 2-row-per-warp full-bandwidth 2D block-wise FP8 E4M3 GEMM processing up to 8 tokens per weight load.
// Sharing each `float4` activation load across 2 output rows doubles L1 efficiency (~244 GB/s on GB10)
// while keeping bit-exact per-token FP32 sum order, zero shared memory, and zero activation quant.
// Grid: ((rows + 7) / 8, (batch + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_fp8_b2d_gemm_tile8(
    const unsigned char* __restrict__ w,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int block_rows,
    unsigned int block_cols,
    unsigned int batch
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= rows) return;
    unsigned int r1 = r0 + 1u;
    bool has1 = r1 < rows;

    unsigned int b0 = blockIdx.y * 8u;
    unsigned int bn = batch - b0;
    if (bn > 8u) bn = 8u;

    unsigned int sc_cols = (cols + block_cols - 1u) / block_cols;
    const float* srow0 = scales + (size_t)(r0 / block_rows) * sc_cols;
    const float* srow1 = scales + (size_t)((has1 ? r1 : r0) / block_rows) * sc_cols;
    const uint4* wv0 = reinterpret_cast<const uint4*>(w + (size_t)r0 * cols);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w + (size_t)(has1 ? r1 : r0) * cols);
    unsigned int n16 = cols >> 4;
    unsigned int bc16 = block_cols >> 4;

    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int i = lane; i < n16; i += 32u) {
        unsigned int bc = i / bc16;
        float sc0 = __ldg(&srow0[bc]);
        float sc1 = __ldg(&srow1[bc]);
        uint4 wb0 = __ldg(&wv0[i]);
        uint4 wb1 = __ldg(&wv1[i]);
        unsigned int w0a[4] = {wb0.x, wb0.y, wb0.z, wb0.w};
        unsigned int w1a[4] = {wb1.x, wb1.y, wb1.z, wb1.w};

        #pragma unroll
        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            float2 p0, p1, q0, q1;
            l3_decode_e4m3x4(w0a[sub], p0, p1);
            l3_decode_e4m3x4(w1a[sub], q0, q1);
            float u0 = p0.x * sc0, u1 = p0.y * sc0, u2 = p1.x * sc0, u3 = p1.y * sc0;
            float v0 = q0.x * sc1, v1 = q0.y * sc1, v2 = q1.x * sc1, v3 = q1.y * sc1;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; ++t) {
                if (t < bn) {
                    float4 xv = __ldg(reinterpret_cast<const float4*>(x + (size_t)(b0 + t) * cols) + i * 4u + sub);
                    a0[t] = fmaf(u0, xv.x, fmaf(u1, xv.y, fmaf(u2, xv.z, fmaf(u3, xv.w, a0[t]))));
                    a1[t] = fmaf(v0, xv.x, fmaf(v1, xv.y, fmaf(v2, xv.z, fmaf(v3, xv.w, a1[t]))));
                }
            }
        }
    }

    #pragma unroll
    for (unsigned int t = 0u; t < 8u; ++t) {
        if (t < bn) {
            float s0 = l3_warp_sum(a0[t]);
            float s1 = l3_warp_sum(a1[t]);
            if (lane == 0u) {
                out[(size_t)(b0 + t) * rows + r0] = s0;
                if (has1) out[(size_t)(b0 + t) * rows + r1] = s1;
            }
        }
    }
}

// Fused 5-output FP8 block-2D tiled GEMM for KDA `(q, k, v, f, g)` projections sharing the same
// `normed` input `x[batch, cols]`: reads `x` ONCE per 5 weight rows instead of 5x across 5 kernels.
// Grid: ((rows + 3) / 4, (batch + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_fp8_b2d_qkvfg_tile8(
    const unsigned char* __restrict__ w0, const float* __restrict__ s0,
    const unsigned char* __restrict__ w1, const float* __restrict__ s1,
    const unsigned char* __restrict__ w2, const float* __restrict__ s2,
    const unsigned char* __restrict__ w3, const float* __restrict__ s3,
    const unsigned char* __restrict__ w4, const float* __restrict__ s4,
    const float* __restrict__ x,
    float* __restrict__ o0,
    float* __restrict__ o1,
    float* __restrict__ o2,
    float* __restrict__ o3,
    float* __restrict__ o4,
    unsigned int rows,
    unsigned int cols,
    unsigned int block_rows,
    unsigned int block_cols,
    unsigned int batch
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    if (r >= rows) return;

    unsigned int b0 = blockIdx.y * 8u;
    unsigned int bn = batch - b0;
    if (bn > 8u) bn = 8u;

    unsigned int sc_cols = (cols + block_cols - 1u) / block_cols;
    size_t srow = (size_t)(r / block_rows) * sc_cols;
    const uint4* wp0 = reinterpret_cast<const uint4*>(w0 + (size_t)r * cols);
    const uint4* wp1 = reinterpret_cast<const uint4*>(w1 + (size_t)r * cols);
    const uint4* wp2 = reinterpret_cast<const uint4*>(w2 + (size_t)r * cols);
    const uint4* wp3 = reinterpret_cast<const uint4*>(w3 + (size_t)r * cols);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w4 + (size_t)r * cols);
    unsigned int n16 = cols >> 4;
    unsigned int bc16 = block_cols >> 4;

    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a4[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int i = lane; i < n16; i += 32u) {
        unsigned int bc = i / bc16;
        float c0 = __ldg(&s0[srow + bc]);
        float c1 = __ldg(&s1[srow + bc]);
        float c2 = __ldg(&s2[srow + bc]);
        float c3 = __ldg(&s3[srow + bc]);
        float c4 = __ldg(&s4[srow + bc]);
        uint4 wb0 = __ldg(&wp0[i]);
        uint4 wb1 = __ldg(&wp1[i]);
        uint4 wb2 = __ldg(&wp2[i]);
        uint4 wb3 = __ldg(&wp3[i]);
        uint4 wb4 = __ldg(&wp4[i]);
        unsigned int m0[4] = {wb0.x, wb0.y, wb0.z, wb0.w};
        unsigned int m1[4] = {wb1.x, wb1.y, wb1.z, wb1.w};
        unsigned int m2[4] = {wb2.x, wb2.y, wb2.z, wb2.w};
        unsigned int m3[4] = {wb3.x, wb3.y, wb3.z, wb3.w};
        unsigned int m4[4] = {wb4.x, wb4.y, wb4.z, wb4.w};

        #pragma unroll
        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            float2 p0, p1, q0, q1, r0, r1, t0, t1, u0, u1;
            l3_decode_e4m3x4(m0[sub], p0, p1);
            l3_decode_e4m3x4(m1[sub], q0, q1);
            l3_decode_e4m3x4(m2[sub], r0, r1);
            l3_decode_e4m3x4(m3[sub], t0, t1);
            l3_decode_e4m3x4(m4[sub], u0, u1);
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; ++t) {
                if (t < bn) {
                    float4 xv = __ldg(reinterpret_cast<const float4*>(x + (size_t)(b0 + t) * cols) + i * 4u + sub);
                    a0[t] = fmaf(c0, fmaf(p0.x, xv.x, fmaf(p0.y, xv.y, fmaf(p1.x, xv.z, p1.y * xv.w))), a0[t]);
                    a1[t] = fmaf(c1, fmaf(q0.x, xv.x, fmaf(q0.y, xv.y, fmaf(q1.x, xv.z, q1.y * xv.w))), a1[t]);
                    a2[t] = fmaf(c2, fmaf(r0.x, xv.x, fmaf(r0.y, xv.y, fmaf(r1.x, xv.z, r1.y * xv.w))), a2[t]);
                    a3[t] = fmaf(c3, fmaf(t0.x, xv.x, fmaf(t0.y, xv.y, fmaf(t1.x, xv.z, t1.y * xv.w))), a3[t]);
                    a4[t] = fmaf(c4, fmaf(u0.x, xv.x, fmaf(u0.y, xv.y, fmaf(u1.x, xv.z, u1.y * xv.w))), a4[t]);
                }
            }
        }
    }

    #pragma unroll
    for (unsigned int t = 0u; t < 8u; ++t) {
        if (t < bn) {
            float v0 = l3_warp_sum(a0[t]);
            float v1 = l3_warp_sum(a1[t]);
            float v2 = l3_warp_sum(a2[t]);
            float v3 = l3_warp_sum(a3[t]);
            float v4 = l3_warp_sum(a4[t]);
            if (lane == 0u) {
                size_t idx = (size_t)(b0 + t) * rows + r;
                o0[idx] = v0;
                o1[idx] = v1;
                o2[idx] = v2;
                o3[idx] = v3;
                o4[idx] = v4;
            }
        }
    }
}

// ============================================================================
// 9. Grouped / Token-Tiled NVFP4 MoE (Prefill & Speculative Verify)
// ============================================================================

// Packs all local expert hits in `expert_ids[0..batch * top_k]` into tiles of up to 8 tokens
// sharing the same local expert `le in 0..local_exp_count` (`local_exp_count <= 512`).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_moe_build_tiles(
    const unsigned int* __restrict__ expert_ids,
    unsigned int* __restrict__ tile_meta,
    unsigned int* __restrict__ tile_toks,
    unsigned int* __restrict__ tile_slots,
    unsigned int* __restrict__ num_tiles_out,
    unsigned int batch,
    unsigned int top_k,
    unsigned int local_exp_start,
    unsigned int local_exp_count
) {
    __shared__ unsigned int s_cnt[512];
    __shared__ unsigned int s_base[512];
    __shared__ unsigned int s_pos[512];

    unsigned int tid = threadIdx.x;
    for (unsigned int e = tid; e < local_exp_count; e += 256u) {
        s_cnt[e] = 0u;
        s_pos[e] = 0u;
    }
    __syncthreads();

    unsigned int total_slots = batch * top_k;
    for (unsigned int idx = tid; idx < total_slots; idx += 256u) {
        unsigned int eid = expert_ids[idx];
        unsigned int le = 0u;
        if (l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) {
            atomicAdd(&s_cnt[le], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        unsigned int acc = 0u;
        for (unsigned int e = 0u; e < local_exp_count; ++e) {
            s_base[e] = acc;
            unsigned int c = s_cnt[e];
            if (c > 0u) acc += (c + 7u) >> 3;
        }
        num_tiles_out[0] = acc;
    }
    __syncthreads();

    for (unsigned int e = tid; e < local_exp_count; e += 256u) {
        unsigned int c = s_cnt[e];
        if (c == 0u) continue;
        unsigned int nt = (c + 7u) >> 3;
        unsigned int base = s_base[e];
        for (unsigned int k = 0u; k < nt; ++k) {
            unsigned int rem = c - k * 8u;
            unsigned int len = (rem > 8u) ? 8u : rem;
            unsigned int tidx = base + k;
            tile_meta[tidx * 2u + 0u] = e;
            tile_meta[tidx * 2u + 1u] = len;
        }
    }
    __syncthreads();

    for (unsigned int idx = tid; idx < total_slots; idx += 256u) {
        unsigned int eid = expert_ids[idx];
        unsigned int le = 0u;
        if (l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) {
            unsigned int off = atomicAdd(&s_pos[le], 1u);
            unsigned int tidx = s_base[le] + (off >> 3);
            unsigned int slot_in_tile = off & 7u;
            tile_toks[tidx * 8u + slot_in_tile] = idx / top_k;
            tile_slots[tidx * 8u + slot_in_tile] = idx % top_k;
        }
    }
}

// Grouped NVFP4 gate + up + clamped SwiGLU loading each expert's NVFP4 weights ONCE per up-to-8-token tile.
// Grid: ((inter + 3) / 4, max_tiles, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_nvfp4_grouped_gate_up_swiglu(
    const unsigned char* __restrict__ gate_codes,
    const unsigned char* __restrict__ gate_scales,
    const float* __restrict__ gate_factors,
    const unsigned char* __restrict__ up_codes,
    const unsigned char* __restrict__ up_scales,
    const float* __restrict__ up_factors,
    const float* __restrict__ x,
    const unsigned int* __restrict__ tile_meta,
    const unsigned int* __restrict__ tile_toks,
    const unsigned int* __restrict__ tile_slots,
    const unsigned int* __restrict__ num_tiles_ptr,
    float* __restrict__ act_out,
    unsigned int inter,
    unsigned int hidden,
    unsigned int top_k,
    float limit
) {
    unsigned int tile_id = blockIdx.y;
    if (tile_id >= num_tiles_ptr[0]) return;

    __shared__ unsigned int s_toks[8];
    __shared__ unsigned int s_slots[8];
    unsigned int le = tile_meta[tile_id * 2u + 0u];
    unsigned int nt = tile_meta[tile_id * 2u + 1u];
    if (threadIdx.x < 8u) {
        s_toks[threadIdx.x] = (threadIdx.x < nt) ? tile_toks[tile_id * 8u + threadIdx.x] : 0u;
        s_slots[threadIdx.x] = (threadIdx.x < nt) ? tile_slots[tile_id * 8u + threadIdx.x] : 0u;
    }
    __syncthreads();

    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= inter) return;
    unsigned int r1 = r0 + 1u;
    bool has1 = r1 < inter;

    size_t c_exp_stride = (size_t)inter * (hidden >> 1);
    size_t s_exp_stride = (size_t)inter * (hidden >> 4);
    unsigned int n16 = hidden >> 4;
    float ga0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ga1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ua0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ua1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if ((n16 & 1u) == 0u) {
        // 2-row-per-warp 128-bit `uint4` NVFP4 loads sharing `x` across 4 matrix rows (gate0/1 + up0/1)
        // with block scales factored outside the 8-element dot product.
        unsigned int n32 = n16 >> 1;
        unsigned int rr1 = has1 ? r1 : r0;
        const uint4* gcv0 = reinterpret_cast<const uint4*>(gate_codes + le * c_exp_stride + (size_t)r0 * (hidden >> 1));
        const uint4* gcv1 = reinterpret_cast<const uint4*>(gate_codes + le * c_exp_stride + (size_t)rr1 * (hidden >> 1));
        const uint4* ucv0 = reinterpret_cast<const uint4*>(up_codes + le * c_exp_stride + (size_t)r0 * (hidden >> 1));
        const uint4* ucv1 = reinterpret_cast<const uint4*>(up_codes + le * c_exp_stride + (size_t)rr1 * (hidden >> 1));
        const unsigned short* gsv0 =
            reinterpret_cast<const unsigned short*>(gate_scales + le * s_exp_stride + (size_t)r0 * (hidden >> 4));
        const unsigned short* gsv1 =
            reinterpret_cast<const unsigned short*>(gate_scales + le * s_exp_stride + (size_t)rr1 * (hidden >> 4));
        const unsigned short* usv0 =
            reinterpret_cast<const unsigned short*>(up_scales + le * s_exp_stride + (size_t)r0 * (hidden >> 4));
        const unsigned short* usv1 =
            reinterpret_cast<const unsigned short*>(up_scales + le * s_exp_stride + (size_t)rr1 * (hidden >> 4));

        for (unsigned int b = lane; b < n32; b += 32u) {
            uint4 gw0 = __ldg(&gcv0[b]);
            uint4 gw1 = __ldg(&gcv1[b]);
            uint4 uw0 = __ldg(&ucv0[b]);
            uint4 uw1 = __ldg(&ucv1[b]);
            unsigned short gs0p = __ldg(&gsv0[b]);
            unsigned short gs1p = __ldg(&gsv1[b]);
            unsigned short us0p = __ldg(&usv0[b]);
            unsigned short us1p = __ldg(&usv1[b]);
            float g0a = l3_e4m3_to_f32((unsigned char)(gs0p & 0xffu));
            float g0b = l3_e4m3_to_f32((unsigned char)(gs0p >> 8));
            float g1a = l3_e4m3_to_f32((unsigned char)(gs1p & 0xffu));
            float g1b = l3_e4m3_to_f32((unsigned char)(gs1p >> 8));
            float u0a = l3_e4m3_to_f32((unsigned char)(us0p & 0xffu));
            float u0b = l3_e4m3_to_f32((unsigned char)(us0p >> 8));
            float u1a = l3_e4m3_to_f32((unsigned char)(us1p & 0xffu));
            float u1b = l3_e4m3_to_f32((unsigned char)(us1p >> 8));
            unsigned int gw0w[4] = {gw0.x, gw0.y, gw0.z, gw0.w};
            unsigned int gw1w[4] = {gw1.x, gw1.y, gw1.z, gw1.w};
            unsigned int uw0w[4] = {uw0.x, uw0.y, uw0.z, uw0.w};
            unsigned int uw1w[4] = {uw1.x, uw1.y, uw1.z, uw1.w};

            #pragma unroll
            for (unsigned int sub = 0u; sub < 4u; ++sub) {
                float sg0 = (sub < 2u) ? g0a : g0b;
                float sg1 = (sub < 2u) ? g1a : g1b;
                float su0 = (sub < 2u) ? u0a : u0b;
                float su1 = (sub < 2u) ? u1a : u1b;
                float2 p0, p1, p2, p3, q0, q1, q2, q3, c0, c1, c2, c3, d0, d1, d2, d3;
                l3_decode_e2m1x8(gw0w[sub], p0, p1, p2, p3);
                l3_decode_e2m1x8(gw1w[sub], q0, q1, q2, q3);
                l3_decode_e2m1x8(uw0w[sub], c0, c1, c2, c3);
                l3_decode_e2m1x8(uw1w[sub], d0, d1, d2, d3);
                for (unsigned int k = 0u; k < nt; ++k) {
                    const float4* xb =
                        reinterpret_cast<const float4*>(x + (size_t)s_toks[k] * hidden) + b * 8u + sub * 2u;
                    float4 x0 = __ldg(&xb[0]);
                    float4 x1 = __ldg(&xb[1]);
                    ga0[k] = fmaf(sg0, fmaf(p0.x, x0.x, fmaf(p0.y, x0.y, fmaf(p1.x, x0.z, fmaf(p1.y, x0.w,
                             fmaf(p2.x, x1.x, fmaf(p2.y, x1.y, fmaf(p3.x, x1.z, p3.y * x1.w))))))), ga0[k]);
                    ga1[k] = fmaf(sg1, fmaf(q0.x, x0.x, fmaf(q0.y, x0.y, fmaf(q1.x, x0.z, fmaf(q1.y, x0.w,
                             fmaf(q2.x, x1.x, fmaf(q2.y, x1.y, fmaf(q3.x, x1.z, q3.y * x1.w))))))), ga1[k]);
                    ua0[k] = fmaf(su0, fmaf(c0.x, x0.x, fmaf(c0.y, x0.y, fmaf(c1.x, x0.z, fmaf(c1.y, x0.w,
                             fmaf(c2.x, x1.x, fmaf(c2.y, x1.y, fmaf(c3.x, x1.z, c3.y * x1.w))))))), ua0[k]);
                    ua1[k] = fmaf(su1, fmaf(d0.x, x0.x, fmaf(d0.y, x0.y, fmaf(d1.x, x0.z, fmaf(d1.y, x0.w,
                             fmaf(d2.x, x1.x, fmaf(d2.y, x1.y, fmaf(d3.x, x1.z, d3.y * x1.w))))))), ua1[k]);
                }
            }
        }
    } else {
        unsigned int rr1 = has1 ? r1 : r0;
        const uint2* gcv0 = reinterpret_cast<const uint2*>(gate_codes + le * c_exp_stride + (size_t)r0 * (hidden >> 1));
        const uint2* gcv1 = reinterpret_cast<const uint2*>(gate_codes + le * c_exp_stride + (size_t)rr1 * (hidden >> 1));
        const unsigned char* gsv0 = gate_scales + le * s_exp_stride + (size_t)r0 * (hidden >> 4);
        const unsigned char* gsv1 = gate_scales + le * s_exp_stride + (size_t)rr1 * (hidden >> 4);
        const uint2* ucv0 = reinterpret_cast<const uint2*>(up_codes + le * c_exp_stride + (size_t)r0 * (hidden >> 1));
        const uint2* ucv1 = reinterpret_cast<const uint2*>(up_codes + le * c_exp_stride + (size_t)rr1 * (hidden >> 1));
        const unsigned char* usv0 = up_scales + le * s_exp_stride + (size_t)r0 * (hidden >> 4);
        const unsigned char* usv1 = up_scales + le * s_exp_stride + (size_t)rr1 * (hidden >> 4);
        for (unsigned int b = lane; b < n16; b += 32u) {
            uint2 gw0 = __ldg(&gcv0[b]), gw1 = __ldg(&gcv1[b]);
            uint2 uw0 = __ldg(&ucv0[b]), uw1 = __ldg(&ucv1[b]);
            float sg0 = l3_e4m3_to_f32(__ldg(&gsv0[b])), sg1 = l3_e4m3_to_f32(__ldg(&gsv1[b]));
            float su0 = l3_e4m3_to_f32(__ldg(&usv0[b])), su1 = l3_e4m3_to_f32(__ldg(&usv1[b]));
            unsigned int gw0w[2] = {gw0.x, gw0.y}, gw1w[2] = {gw1.x, gw1.y};
            unsigned int uw0w[2] = {uw0.x, uw0.y}, uw1w[2] = {uw1.x, uw1.y};
            #pragma unroll
            for (unsigned int sub = 0u; sub < 2u; ++sub) {
                float2 p0, p1, p2, p3, q0, q1, q2, q3, c0, c1, c2, c3, d0, d1, d2, d3;
                l3_decode_e2m1x8(gw0w[sub], p0, p1, p2, p3);
                l3_decode_e2m1x8(gw1w[sub], q0, q1, q2, q3);
                l3_decode_e2m1x8(uw0w[sub], c0, c1, c2, c3);
                l3_decode_e2m1x8(uw1w[sub], d0, d1, d2, d3);
                for (unsigned int k = 0u; k < nt; ++k) {
                    const float4* xb =
                        reinterpret_cast<const float4*>(x + (size_t)s_toks[k] * hidden) + b * 4u + sub * 2u;
                    float4 x0 = __ldg(&xb[0]), x1 = __ldg(&xb[1]);
                    ga0[k] = fmaf(sg0, fmaf(p0.x, x0.x, fmaf(p0.y, x0.y, fmaf(p1.x, x0.z, fmaf(p1.y, x0.w,
                             fmaf(p2.x, x1.x, fmaf(p2.y, x1.y, fmaf(p3.x, x1.z, p3.y * x1.w))))))), ga0[k]);
                    ga1[k] = fmaf(sg1, fmaf(q0.x, x0.x, fmaf(q0.y, x0.y, fmaf(q1.x, x0.z, fmaf(q1.y, x0.w,
                             fmaf(q2.x, x1.x, fmaf(q2.y, x1.y, fmaf(q3.x, x1.z, q3.y * x1.w))))))), ga1[k]);
                    ua0[k] = fmaf(su0, fmaf(c0.x, x0.x, fmaf(c0.y, x0.y, fmaf(c1.x, x0.z, fmaf(c1.y, x0.w,
                             fmaf(c2.x, x1.x, fmaf(c2.y, x1.y, fmaf(c3.x, x1.z, c3.y * x1.w))))))), ua0[k]);
                    ua1[k] = fmaf(su1, fmaf(d0.x, x0.x, fmaf(d0.y, x0.y, fmaf(d1.x, x0.z, fmaf(d1.y, x0.w,
                             fmaf(d2.x, x1.x, fmaf(d2.y, x1.y, fmaf(d3.x, x1.z, d3.y * x1.w))))))), ua1[k]);
                }
            }
        }
    }

    float gf = gate_factors[le];
    float uf = up_factors[le];
    for (unsigned int k = 0u; k < nt; ++k) {
        float gv0 = l3_warp_sum(ga0[k]) * gf;
        float uv0 = l3_warp_sum(ua0[k]) * uf;
        float gv1 = l3_warp_sum(ga1[k]) * gf;
        float uv1 = l3_warp_sum(ua1[k]) * uf;
        if (lane == 0u) {
            size_t base = ((size_t)s_toks[k] * top_k + s_slots[k]) * inter;
            float g0 = l3_silu(gv0), u0 = uv0;
            if (limit > 0.0f) { g0 = fminf(g0, limit); u0 = fmaxf(-limit, fminf(limit, u0)); }
            act_out[base + r0] = g0 * u0;
            if (has1) {
                float g1 = l3_silu(gv1), u1 = uv1;
                if (limit > 0.0f) { g1 = fminf(g1, limit); u1 = fmaxf(-limit, fminf(limit, u1)); }
                act_out[base + r1] = g1 * u1;
            }
        }
    }
}

// 2-row-per-warp grouped NVFP4 down projection loading each expert's down weights ONCE per up-to-8-token
// tile and sharing `act_in` loads across 2 output rows, writing deterministic per-(tok, slot) weighted
// outputs into `slot_out[(tok * top_k + slot), hidden]`.
// Grid: ((hidden + 7) / 8, max_tiles, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_nvfp4_grouped_down_slots(
    const unsigned char* __restrict__ down_codes,
    const unsigned char* __restrict__ down_scales,
    const float* __restrict__ down_factors,
    const float* __restrict__ act_in,
    const float* __restrict__ expert_weights,
    const unsigned int* __restrict__ tile_meta,
    const unsigned int* __restrict__ tile_toks,
    const unsigned int* __restrict__ tile_slots,
    const unsigned int* __restrict__ num_tiles_ptr,
    float* __restrict__ slot_out,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k
) {
    unsigned int tile_id = blockIdx.y;
    if (tile_id >= num_tiles_ptr[0]) return;

    __shared__ unsigned int s_toks[8];
    __shared__ unsigned int s_slots[8];
    unsigned int le = tile_meta[tile_id * 2u + 0u];
    unsigned int nt = tile_meta[tile_id * 2u + 1u];
    if (threadIdx.x < 8u) {
        s_toks[threadIdx.x] = (threadIdx.x < nt) ? tile_toks[tile_id * 8u + threadIdx.x] : 0u;
        s_slots[threadIdx.x] = (threadIdx.x < nt) ? tile_slots[tile_id * 8u + threadIdx.x] : 0u;
    }
    __syncthreads();

    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= hidden) return;
    unsigned int r1 = r0 + 1u;
    bool has1 = r1 < hidden;

    size_t c_exp_stride = (size_t)hidden * (inter >> 1);
    size_t s_exp_stride = (size_t)hidden * (inter >> 4);
    unsigned int n16 = inter >> 4;
    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if ((n16 & 1u) == 0u) {
        unsigned int n32 = n16 >> 1;
        const uint4* dcv0 = reinterpret_cast<const uint4*>(down_codes + le * c_exp_stride + (size_t)r0 * (inter >> 1));
        const uint4* dcv1 =
            reinterpret_cast<const uint4*>(down_codes + le * c_exp_stride + (size_t)(has1 ? r1 : r0) * (inter >> 1));
        const unsigned short* dsv0 =
            reinterpret_cast<const unsigned short*>(down_scales + le * s_exp_stride + (size_t)r0 * (inter >> 4));
        const unsigned short* dsv1 = reinterpret_cast<const unsigned short*>(
            down_scales + le * s_exp_stride + (size_t)(has1 ? r1 : r0) * (inter >> 4));
        for (unsigned int b = lane; b < n32; b += 32u) {
            uint4 dw0 = __ldg(&dcv0[b]);
            uint4 dw1 = __ldg(&dcv1[b]);
            unsigned short ds0p = __ldg(&dsv0[b]);
            unsigned short ds1p = __ldg(&dsv1[b]);
            float s0a = l3_e4m3_to_f32((unsigned char)(ds0p & 0xffu));
            float s0b = l3_e4m3_to_f32((unsigned char)(ds0p >> 8));
            float s1a = l3_e4m3_to_f32((unsigned char)(ds1p & 0xffu));
            float s1b = l3_e4m3_to_f32((unsigned char)(ds1p >> 8));
            unsigned int w0w[4] = {dw0.x, dw0.y, dw0.z, dw0.w};
            unsigned int w1w[4] = {dw1.x, dw1.y, dw1.z, dw1.w};
            #pragma unroll
            for (unsigned int sub = 0u; sub < 4u; ++sub) {
                float sc0 = (sub < 2u) ? s0a : s0b;
                float sc1 = (sub < 2u) ? s1a : s1b;
                float2 p0, p1, p2, p3, q0, q1, q2, q3;
                l3_decode_e2m1x8(w0w[sub], p0, p1, p2, p3);
                l3_decode_e2m1x8(w1w[sub], q0, q1, q2, q3);
                #pragma unroll
                for (unsigned int k = 0u; k < 8u; ++k) {
                    if (k < nt) {
                        const float4* ab =
                            reinterpret_cast<const float4*>(act_in + ((size_t)s_toks[k] * top_k + s_slots[k]) * inter)
                            + b * 8u + sub * 2u;
                        float4 v0 = __ldg(&ab[0]), v1 = __ldg(&ab[1]);
                        a0[k] = fmaf(sc0, fmaf(p0.x, v0.x, fmaf(p0.y, v0.y, fmaf(p1.x, v0.z, fmaf(p1.y, v0.w,
                                fmaf(p2.x, v1.x, fmaf(p2.y, v1.y, fmaf(p3.x, v1.z, p3.y * v1.w))))))), a0[k]);
                        a1[k] = fmaf(sc1, fmaf(q0.x, v0.x, fmaf(q0.y, v0.y, fmaf(q1.x, v0.z, fmaf(q1.y, v0.w,
                                fmaf(q2.x, v1.x, fmaf(q2.y, v1.y, fmaf(q3.x, v1.z, q3.y * v1.w))))))), a1[k]);
                    }
                }
            }
        }
    } else {
        const uint2* dcv0 = reinterpret_cast<const uint2*>(down_codes + le * c_exp_stride + (size_t)r0 * (inter >> 1));
        const uint2* dcv1 =
            reinterpret_cast<const uint2*>(down_codes + le * c_exp_stride + (size_t)(has1 ? r1 : r0) * (inter >> 1));
        const unsigned char* dsv0 = down_scales + le * s_exp_stride + (size_t)r0 * (inter >> 4);
        const unsigned char* dsv1 = down_scales + le * s_exp_stride + (size_t)(has1 ? r1 : r0) * (inter >> 4);
        for (unsigned int b = lane; b < n16; b += 32u) {
            uint2 dw0 = __ldg(&dcv0[b]);
            uint2 dw1 = __ldg(&dcv1[b]);
            float sc0 = l3_e4m3_to_f32(__ldg(&dsv0[b]));
            float sc1 = l3_e4m3_to_f32(__ldg(&dsv1[b]));
            unsigned int w0w[2] = {dw0.x, dw0.y};
            unsigned int w1w[2] = {dw1.x, dw1.y};
            #pragma unroll
            for (unsigned int sub = 0u; sub < 2u; ++sub) {
                float2 p0, p1, p2, p3, q0, q1, q2, q3;
                l3_decode_e2m1x8(w0w[sub], p0, p1, p2, p3);
                l3_decode_e2m1x8(w1w[sub], q0, q1, q2, q3);
                #pragma unroll
                for (unsigned int k = 0u; k < 8u; ++k) {
                    if (k < nt) {
                        const float4* ab =
                            reinterpret_cast<const float4*>(act_in + ((size_t)s_toks[k] * top_k + s_slots[k]) * inter)
                            + b * 4u + sub * 2u;
                        float4 v0 = __ldg(&ab[0]), v1 = __ldg(&ab[1]);
                        a0[k] = fmaf(sc0, fmaf(p0.x, v0.x, fmaf(p0.y, v0.y, fmaf(p1.x, v0.z, fmaf(p1.y, v0.w,
                                fmaf(p2.x, v1.x, fmaf(p2.y, v1.y, fmaf(p3.x, v1.z, p3.y * v1.w))))))), a0[k]);
                        a1[k] = fmaf(sc1, fmaf(q0.x, v0.x, fmaf(q0.y, v0.y, fmaf(q1.x, v0.z, fmaf(q1.y, v0.w,
                                fmaf(q2.x, v1.x, fmaf(q2.y, v1.y, fmaf(q3.x, v1.z, q3.y * v1.w))))))), a1[k]);
                    }
                }
            }
        }
    }

    float df = down_factors[le];
    #pragma unroll
    for (unsigned int k = 0u; k < 8u; ++k) {
        if (k < nt) {
            float v0 = l3_warp_sum(a0[k]);
            float v1 = l3_warp_sum(a1[k]);
            if (lane == 0u) {
                size_t idx = (size_t)s_toks[k] * top_k + s_slots[k];
                float wt = expert_weights[idx] * df;
                slot_out[idx * hidden + r0] = v0 * wt;
                if (has1) slot_out[idx * hidden + r1] = v1 * wt;
            }
        }
    }
}

// Deterministic slot-ordered reduction of local experts' down outputs into `mlp_out[batch, hidden]`.
// Preserves exact bit-for-bit addition order `slot = 0..top_k` (zero atomic non-determinism).
// Grid: ((hidden + 255) / 256, batch, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_moe_reduce_slots_accum(
    const float* __restrict__ slot_out,
    const unsigned int* __restrict__ expert_ids,
    float* __restrict__ mlp_out,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int local_exp_start,
    unsigned int local_exp_count
) {
    unsigned int r = blockIdx.x * 256u + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (r >= hidden) return;
    float sum = 0.0f;
    for (unsigned int slot = 0; slot < top_k; ++slot) {
        unsigned int eid = expert_ids[(size_t)t * top_k + slot];
        unsigned int le = 0u;
        if (!l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) continue;
        sum += slot_out[((size_t)t * top_k + slot) * hidden + r];
    }
    mlp_out[(size_t)t * hidden + r] += sum;
}

// Fast GPU zeroing for `Ling3Cuda::reset()` (eliminates CPU zero-alloc + HtoD upload latency).
// Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_zero_f32(float* __restrict__ dst, unsigned int n) {
    unsigned int i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

// ============================================================================
// 10. Shared-KV 8-Head Tiled MLA (`kvlora=512, rope=64, v_dim=128`)
// ============================================================================
//
// In MLA (MQA), all heads share one `[576]` KV vector per token. Launching 8 heads per CTA
// (1 warp per head) with `K_TILE = 4` cooperative `float4` shared-memory loads reduces KV DRAM
// traffic by ~7.3x on 22-head GB10 ranks and cuts `__syncthreads()` barriers by 12x.
// Grid: ((local_nh + 7) / 8, batch, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_csa_mla_attn_gate_d512(
    const float* __restrict__ q_abs_rot,
    const unsigned char* __restrict__ kv_cache,
    const unsigned short* __restrict__ w_vc,
    const float* __restrict__ g_head,
    const unsigned int* __restrict__ selected_tokens,
    const unsigned int* __restrict__ selected_counts,
    float* __restrict__ out,
    unsigned int pos,
    unsigned int local_nh,
    unsigned int max_selected,
    unsigned int use_sparse,
    float scale,
    unsigned int kv_mode
) {
    constexpr unsigned int KVL = 512u;
    constexpr unsigned int ROPE = 64u;
    constexpr unsigned int KV_STRIDE = 576u;
    constexpr unsigned int KV_F4 = 144u; // 576 / 4
    constexpr unsigned int VD = 128u;
    size_t kv_rb = l3_kv_row_bytes(KVL, ROPE, kv_mode);

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int hi = blockIdx.x * 8u + warp;
    unsigned int b = blockIdx.y;
    bool valid = (hi < local_nh);

    unsigned int n_sel = use_sparse ? selected_counts[b] : (pos + b + 1u);
    const unsigned int* sel = selected_tokens + (size_t)b * max_selected;

    float q_reg[18];
    float ctx_reg[16];
    if (valid) {
        const float* q = q_abs_rot + ((size_t)b * local_nh + hi) * KV_STRIDE;
        #pragma unroll
        for (unsigned int m = 0; m < 18u; ++m) q_reg[m] = q[m * 32u + lane];
    }
    #pragma unroll
    for (unsigned int m = 0; m < 16u; ++m) ctx_reg[m] = 0.0f;

    __shared__ __align__(16) float sm_kv[4][KV_STRIDE];
    __shared__ float sm_ctx[8][KVL];

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (unsigned int k0 = 0u; k0 < n_sel; k0 += 4u) {
        unsigned int k_cnt = (k0 + 4u <= n_sel) ? 4u : (n_sel - k0);
        if (kv_mode == 0u) {
            unsigned int total_f4 = k_cnt * KV_F4;
            for (unsigned int idx = tid; idx < total_f4; idx += 256u) {
                unsigned int kk = idx / KV_F4;
                unsigned int f4 = idx - kk * KV_F4;
                unsigned int tok_idx = use_sparse ? sel[k0 + kk] : (k0 + kk);
                const float4* src = reinterpret_cast<const float4*>(kv_cache + (size_t)tok_idx * kv_rb);
                *reinterpret_cast<float4*>(&sm_kv[kk][f4 * 4u]) = __ldg(&src[f4]);
            }
        } else if (kv_mode == 1u) {
            unsigned int total_f4 = k_cnt * KV_F4;
            for (unsigned int idx = tid; idx < total_f4; idx += 256u) {
                unsigned int kk = idx / KV_F4;
                unsigned int f4 = idx - kk * KV_F4;
                unsigned int tok_idx = use_sparse ? sel[k0 + kk] : (k0 + kk);
                const uint2* src = reinterpret_cast<const uint2*>(kv_cache + (size_t)tok_idx * kv_rb);
                uint2 w = __ldg(&src[f4]);
                float4 fv = make_float4(
                    l3_bf16_to_f32((unsigned short)(w.x & 0xffffu)),
                    l3_bf16_to_f32((unsigned short)(w.x >> 16)),
                    l3_bf16_to_f32((unsigned short)(w.y & 0xffffu)),
                    l3_bf16_to_f32((unsigned short)(w.y >> 16))
                );
                *reinterpret_cast<float4*>(&sm_kv[kk][f4 * 4u]) = fv;
            }
        } else {
            // FP8 mode: 128 E4M3 quads (512 latent) + 16 BF16 quads (64 RoPE) = 144 quads per token.
            unsigned int total_f4 = k_cnt * KV_F4;
            for (unsigned int idx = tid; idx < total_f4; idx += 256u) {
                unsigned int kk = idx / KV_F4;
                unsigned int f4 = idx - kk * KV_F4;
                unsigned int tok_idx = use_sparse ? sel[k0 + kk] : (k0 + kk);
                const unsigned char* row = kv_cache + (size_t)tok_idx * kv_rb;
                if (f4 < 128u) {
                    float sc = __ldg(reinterpret_cast<const float*>(row + KVL + ROPE * 2u));
                    unsigned int wb = __ldg(reinterpret_cast<const unsigned int*>(row) + f4);
                    float2 p0, p1;
                    l3_decode_e4m3x4(wb, p0, p1);
                    *reinterpret_cast<float4*>(&sm_kv[kk][f4 * 4u]) =
                        make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc);
                } else {
                    unsigned int rf4 = f4 - 128u;
                    uint2 w = __ldg(reinterpret_cast<const uint2*>(row + KVL) + rf4);
                    float4 fv = make_float4(
                        l3_bf16_to_f32((unsigned short)(w.x & 0xffffu)),
                        l3_bf16_to_f32((unsigned short)(w.x >> 16)),
                        l3_bf16_to_f32((unsigned short)(w.y & 0xffffu)),
                        l3_bf16_to_f32((unsigned short)(w.y >> 16))
                    );
                    *reinterpret_cast<float4*>(&sm_kv[kk][f4 * 4u]) = fv;
                }
            }
        }
        __syncthreads();

        if (valid) {
            for (unsigned int kk = 0u; kk < k_cnt; ++kk) {
                const float* kv = sm_kv[kk];
                float dot = 0.0f;
                #pragma unroll
                for (unsigned int m = 0; m < 18u; ++m) {
                    dot = fmaf(q_reg[m], kv[m * 32u + lane], dot);
                }
                dot = l3_warp_sum(dot) * scale;
                float new_max = fmaxf(m_max, dot);
                float alpha = (k0 == 0u && kk == 0u) ? 0.0f : expf(m_max - new_max);
                float w = expf(dot - new_max);
                l_sum = l_sum * alpha + w;
                m_max = new_max;
                #pragma unroll
                for (unsigned int m = 0; m < 16u; ++m) {
                    ctx_reg[m] = fmaf(w, kv[m * 32u + lane], ctx_reg[m] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (!valid) return;
    float factor = l3_sigmoid(g_head[(size_t)b * local_nh + hi]) / l_sum;
    #pragma unroll
    for (unsigned int m = 0; m < 16u; ++m) {
        sm_ctx[warp][m * 32u + lane] = ctx_reg[m] * factor;
    }
    __syncwarp();

    const unsigned short* wvc_h = w_vc + (size_t)hi * KVL * VD;
    float* o_row = out + ((size_t)b * local_nh + hi) * VD;
    const float* sc = sm_ctx[warp];
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (unsigned int r = 0u; r < KVL; ++r) {
        float cr = sc[r];
        const unsigned short* wrow = wvc_h + (size_t)r * VD;
        o0 = fmaf(cr, l3_bf16_to_f32(__ldg(&wrow[lane])), o0);
        o1 = fmaf(cr, l3_bf16_to_f32(__ldg(&wrow[lane + 32u])), o1);
        o2 = fmaf(cr, l3_bf16_to_f32(__ldg(&wrow[lane + 64u])), o2);
        o3 = fmaf(cr, l3_bf16_to_f32(__ldg(&wrow[lane + 96u])), o3);
    }
    o_row[lane] = o0;
    o_row[lane + 32u] = o1;
    o_row[lane + 64u] = o2;
    o_row[lane + 96u] = o3;
}
// Shared-KV 8-head tiled bidirectional SWA MLA for official DSpark (`kvlora=512, rope=64, v_dim=128`).
// Grid: ((local_nh + 7) / 8, block_len, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_dspark_mla_attn_gate_d512(
    const float* __restrict__ q_abs_rot,
    const float* __restrict__ swa_kv_cache,
    const float* __restrict__ draft_kv,
    const unsigned short* __restrict__ w_vc,
    const float* __restrict__ g_head,
    float* __restrict__ out,
    unsigned int ctx_pos,
    unsigned int swa_window,
    unsigned int block_len,
    unsigned int local_nh,
    float scale
) {
    constexpr unsigned int KVL = 512u;
    constexpr unsigned int KV_STRIDE = 576u;
    constexpr unsigned int KV_F4 = 144u;
    constexpr unsigned int VD = 128u;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int hi = blockIdx.x * 8u + warp;
    unsigned int b = blockIdx.y;
    bool valid = (hi < local_nh);

    unsigned int n_ctx = (ctx_pos < swa_window) ? ctx_pos : swa_window;
    unsigned int win_start = ctx_pos - n_ctx;
    unsigned int total_kv = n_ctx + block_len;

    float q_reg[18];
    float ctx_reg[16];
    if (valid) {
        const float* q = q_abs_rot + ((size_t)b * local_nh + hi) * KV_STRIDE;
        #pragma unroll
        for (unsigned int m = 0; m < 18u; ++m) q_reg[m] = q[m * 32u + lane];
    }
    #pragma unroll
    for (unsigned int m = 0; m < 16u; ++m) ctx_reg[m] = 0.0f;

    __shared__ __align__(16) float sm_kv[4][KV_STRIDE];
    __shared__ float sm_ctx[8][KVL];

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (unsigned int k0 = 0u; k0 < total_kv; k0 += 4u) {
        unsigned int k_cnt = (k0 + 4u <= total_kv) ? 4u : (total_kv - k0);
        unsigned int total_f4 = k_cnt * KV_F4;
        for (unsigned int idx = tid; idx < total_f4; idx += 256u) {
            unsigned int kk = idx / KV_F4;
            unsigned int f4 = idx - kk * KV_F4;
            unsigned int k = k0 + kk;
            const float* kv_row = (k < n_ctx)
                ? (swa_kv_cache + (size_t)((win_start + k) % swa_window) * KV_STRIDE)
                : (draft_kv + (size_t)(k - n_ctx) * KV_STRIDE);
            const float4* src = reinterpret_cast<const float4*>(kv_row);
            *reinterpret_cast<float4*>(&sm_kv[kk][f4 * 4u]) = __ldg(&src[f4]);
        }
        __syncthreads();

        if (valid) {
            for (unsigned int kk = 0u; kk < k_cnt; ++kk) {
                const float* kv = sm_kv[kk];
                float dot = 0.0f;
                #pragma unroll
                for (unsigned int m = 0; m < 18u; ++m) {
                    dot = fmaf(q_reg[m], kv[m * 32u + lane], dot);
                }
                dot = l3_warp_sum(dot) * scale;
                float new_max = fmaxf(m_max, dot);
                float alpha = (k0 == 0u && kk == 0u) ? 0.0f : expf(m_max - new_max);
                float w = expf(dot - new_max);
                l_sum = l_sum * alpha + w;
                m_max = new_max;
                #pragma unroll
                for (unsigned int m = 0; m < 16u; ++m) {
                    ctx_reg[m] = fmaf(w, kv[m * 32u + lane], ctx_reg[m] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (!valid) return;
    float factor = l3_sigmoid(g_head[(size_t)b * local_nh + hi]) / l_sum;
    #pragma unroll
    for (unsigned int m = 0; m < 16u; ++m) {
        sm_ctx[warp][m * 32u + lane] = ctx_reg[m] * factor;
    }
    __syncwarp();

    const unsigned short* wvc_h = w_vc + (size_t)hi * KVL * VD;
    float* o_row = out + ((size_t)b * local_nh + hi) * VD;
    const float* sc = sm_ctx[warp];
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (unsigned int r = 0u; r < KVL; ++r) {
        float cr = sc[r];
        const unsigned short* wrow = wvc_h + (size_t)r * VD;
        o0 = fmaf(cr, l3_bf16_to_f32(__ldg(&wrow[lane])), o0);
        o1 = fmaf(cr, l3_bf16_to_f32(__ldg(&wrow[lane + 32u])), o1);
        o2 = fmaf(cr, l3_bf16_to_f32(__ldg(&wrow[lane + 64u])), o2);
        o3 = fmaf(cr, l3_bf16_to_f32(__ldg(&wrow[lane + 96u])), o3);
    }
    o_row[lane] = o0;
    o_row[lane + 32u] = o1;
    o_row[lane + 64u] = o2;
    o_row[lane + 96u] = o3;
}

// ============================================================================
// 11. Phase 5A High-Throughput Prefill & Decode Kernels
// ============================================================================

// 64x64 Blackwell (sm_121a) `m16n8k32` FP8 E4M3 Tensor Core GEMM for `128x128` block-scaled weights.
// 4 warps (128 threads) own 64 rows x 64 tokens (`NTILES = 8`), reading each weight tile 4x fewer times
// than the 32x16 kernel. Requires `rows % 64 == 0`, `cols % 128 == 0`, `block_rows == 128`, `block_cols == 128`.
// Grid: (rows / 64, (batch + 63) / 64, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_fp8_b128_tc_gemm_64x64(
    const unsigned char* __restrict__ w,
    const float* __restrict__ w_scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch
) {
    constexpr unsigned int NTILES = 8u; // 64 tokens per CTA
    __shared__ __align__(16) unsigned char smem_w[64][48];
    __shared__ __align__(16) unsigned char smem_x[64][48];
    __shared__ float smem_xs[64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_q = (lane & 3u) << 2;
    unsigned int row_base = blockIdx.x * 64u;
    unsigned int tok_base = blockIdx.y * 64u;
    if (row_base >= rows) return;

    unsigned int n_groups = cols >> 7;
    unsigned int br = row_base >> 7; // all 64 rows share one 128-row scale block
    const float* ws_row = w_scales + (size_t)br * n_groups;

    unsigned int rw = tid >> 1; // 0..63
    unsigned int wh = tid & 1u; // 0 or 1 (16 bytes each = 32 bytes)
    unsigned int r_ld = row_base + rw;
    unsigned int t_ld = tok_base + rw;
    unsigned int r0_sm = warp * 16u + g;
    unsigned int r1_sm = r0_sm + 8u;

    float acc0[NTILES], acc1[NTILES], acc2[NTILES], acc3[NTILES];
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        acc0[nt] = 0.0f; acc1[nt] = 0.0f; acc2[nt] = 0.0f; acc3[nt] = 0.0f;
    }

    for (unsigned int bg = 0u; bg < n_groups; ++bg) {
        float ws = __ldg(&ws_row[bg]);
        if (tid < 64u) {
            unsigned int tx_abs = tok_base + tid;
            smem_xs[tid] = (tx_abs < batch) ? __ldg(&x_scales[(size_t)tx_abs * n_groups + bg]) : 0.0f;
        }
        float p0[NTILES], p1[NTILES], p2[NTILES], p3[NTILES];
        #pragma unroll
        for (unsigned int nt = 0u; nt < NTILES; ++nt) {
            p0[nt] = 0.0f; p1[nt] = 0.0f; p2[nt] = 0.0f; p3[nt] = 0.0f;
        }

        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            unsigned int k_off = bg * 128u + sub * 32u;
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + (size_t)r_ld * cols + k_off + (wh << 4)));
            *reinterpret_cast<uint4*>(&smem_w[rw][wh << 4]) = wv;

            uint4 xv = (t_ld < batch)
                ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)t_ld * cols + k_off + (wh << 4)))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem_x[rw][wh << 4]) = xv;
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

// Fused FP8 block-2D `gate + up + clamped SwiGLU` for `2 <= batch <= 8` reading `x` ONCE per weight chunk.
// Grid: ((rows + 3) / 4, (batch + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_fp8_b2d_gate_up_swiglu_tile8(
    const unsigned char* __restrict__ gw,
    const float* __restrict__ gscales,
    const unsigned char* __restrict__ uw,
    const float* __restrict__ uscales,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int block_rows,
    unsigned int block_cols,
    unsigned int batch,
    float limit
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    if (r >= rows) return;

    unsigned int b0 = blockIdx.y * 8u;
    unsigned int bn = batch - b0;
    if (bn > 8u) bn = 8u;

    unsigned int sc_cols = (cols + block_cols - 1u) / block_cols;
    unsigned int br = r / block_rows;
    const float* gsrow = gscales + (size_t)br * sc_cols;
    const float* usrow = uscales + (size_t)br * sc_cols;
    const uint4* gwv = reinterpret_cast<const uint4*>(gw + (size_t)r * cols);
    const uint4* uwv = reinterpret_cast<const uint4*>(uw + (size_t)r * cols);
    unsigned int n16 = cols >> 4;
    unsigned int bc16 = block_cols >> 4;

    float ga[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ua[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (unsigned int i = lane; i < n16; i += 32u) {
        unsigned int bc = i / bc16;
        float gsc = __ldg(&gsrow[bc]);
        float usc = __ldg(&usrow[bc]);
        uint4 gb = __ldg(&gwv[i]);
        uint4 ub = __ldg(&uwv[i]);
        float2 gp0, gp1, up0, up1;

        l3_decode_e4m3x4(gb.x, gp0, gp1);
        l3_decode_e4m3x4(ub.x, up0, up1);
        for (unsigned int t = 0u; t < bn; ++t) {
            float4 x0 = __ldg(reinterpret_cast<const float4*>(x + (size_t)(b0 + t) * cols) + i * 4u + 0u);
            ga[t] = fmaf(gp0.x * gsc, x0.x, fmaf(gp0.y * gsc, x0.y, fmaf(gp1.x * gsc, x0.z, fmaf(gp1.y * gsc, x0.w, ga[t]))));
            ua[t] = fmaf(up0.x * usc, x0.x, fmaf(up0.y * usc, x0.y, fmaf(up1.x * usc, x0.z, fmaf(up1.y * usc, x0.w, ua[t]))));
        }

        l3_decode_e4m3x4(gb.y, gp0, gp1);
        l3_decode_e4m3x4(ub.y, up0, up1);
        for (unsigned int t = 0u; t < bn; ++t) {
            float4 x1 = __ldg(reinterpret_cast<const float4*>(x + (size_t)(b0 + t) * cols) + i * 4u + 1u);
            ga[t] = fmaf(gp0.x * gsc, x1.x, fmaf(gp0.y * gsc, x1.y, fmaf(gp1.x * gsc, x1.z, fmaf(gp1.y * gsc, x1.w, ga[t]))));
            ua[t] = fmaf(up0.x * usc, x1.x, fmaf(up0.y * usc, x1.y, fmaf(up1.x * usc, x1.z, fmaf(up1.y * usc, x1.w, ua[t]))));
        }

        l3_decode_e4m3x4(gb.z, gp0, gp1);
        l3_decode_e4m3x4(ub.z, up0, up1);
        for (unsigned int t = 0u; t < bn; ++t) {
            float4 x2 = __ldg(reinterpret_cast<const float4*>(x + (size_t)(b0 + t) * cols) + i * 4u + 2u);
            ga[t] = fmaf(gp0.x * gsc, x2.x, fmaf(gp0.y * gsc, x2.y, fmaf(gp1.x * gsc, x2.z, fmaf(gp1.y * gsc, x2.w, ga[t]))));
            ua[t] = fmaf(up0.x * usc, x2.x, fmaf(up0.y * usc, x2.y, fmaf(up1.x * usc, x2.z, fmaf(up1.y * usc, x2.w, ua[t]))));
        }

        l3_decode_e4m3x4(gb.w, gp0, gp1);
        l3_decode_e4m3x4(ub.w, up0, up1);
        for (unsigned int t = 0u; t < bn; ++t) {
            float4 x3 = __ldg(reinterpret_cast<const float4*>(x + (size_t)(b0 + t) * cols) + i * 4u + 3u);
            ga[t] = fmaf(gp0.x * gsc, x3.x, fmaf(gp0.y * gsc, x3.y, fmaf(gp1.x * gsc, x3.z, fmaf(gp1.y * gsc, x3.w, ga[t]))));
            ua[t] = fmaf(up0.x * usc, x3.x, fmaf(up0.y * usc, x3.y, fmaf(up1.x * usc, x3.z, fmaf(up1.y * usc, x3.w, ua[t]))));
        }
    }

    #pragma unroll
    for (unsigned int t = 0u; t < 8u; ++t) {
        if (t < bn) {
            float gv = l3_warp_sum(ga[t]);
            float uv = l3_warp_sum(ua[t]);
            if (lane == 0u) {
                float g = l3_silu(gv);
                float u = uv;
                if (limit > 0.0f) {
                    g = fminf(g, limit);
                    u = fmaxf(-limit, fminf(limit, u));
                }
                out[(size_t)(b0 + t) * rows + r] = g * u;
            }
        }
    }
}

// Parallel KDA `d=128` preparation: normalizes `q` (with `1/sqrt(128)`) and `k` in place,
// replaces `f` with `expf(lower_bound * sigmoid(expf(a_log[h]) * (f + dt_bias[h, j])))`,
// and replaces `b_raw` with `sigmoid(b_raw)`.
// Grid: (num_heads, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_kda_prep_d128(
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ f,
    float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    unsigned int num_heads,
    float lower_bound
) {
    unsigned int h = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int j = threadIdx.x;
    size_t base = ((size_t)t * num_heads + h) * 128u;

    __shared__ float sred[8];

    float qv = q[base + j];
    float kv = k[base + j];
    float qsq = l3_warp_sum(qv * qv);
    float ksq = l3_warp_sum(kv * kv);
    if ((j & 31u) == 0u) {
        sred[j >> 5] = qsq;
        sred[4u + (j >> 5)] = ksq;
    }
    __syncthreads();

    float qt = (sred[0] + sred[1]) + (sred[2] + sred[3]);
    float kt = (sred[4] + sred[5]) + (sred[6] + sred[7]);
    q[base + j] = qv * (rsqrtf(qt + 1e-6f) * rsqrtf(128.0f));
    k[base + j] = kv * rsqrtf(kt + 1e-6f);

    float a_exp = expf(a_log[h]);
    float gk = lower_bound * l3_sigmoid(a_exp * (f[base + j] + dt_bias[(size_t)h * 128u + j]));
    f[base + j] = expf(gk);

    if (j == 0u) {
        b_raw[(size_t)t * num_heads + h] = l3_sigmoid(b_raw[(size_t)t * num_heads + h]);
    }
}

// 4-CTA/head column-split KDA `d=128` recurrence (`4 * num_heads` CTAs saturating all GB10 SMs,
// 3 barriers/token, 0 idle warps, 0 local-memory spills). Expects `q`, `k`, `dec`, `beta` prepared
// by `l3_kda_prep_d128`. Writes unnormalized `out_raw[batch, num_heads, 128]`.
// Grid: (num_heads, 4, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_kda_recurrent_d128_split4(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dec,
    const float* __restrict__ beta_buf,
    float* __restrict__ state,
    float* __restrict__ out_raw,
    unsigned int batch,
    unsigned int num_heads,
    float* __restrict__ state_snaps
) {
    constexpr unsigned int D = 128u;
    constexpr unsigned int QTR = 32u;
    unsigned int h = blockIdx.x;
    unsigned int col0 = blockIdx.y * 32u;
    unsigned int tid = threadIdx.x;
    unsigned int qtr = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int j = col0 + lane;
    unsigned int row0 = qtr * QTR;
    unsigned int total_dim = num_heads * D;

    __shared__ float sq[D];
    __shared__ float sk[D];
    __shared__ float sdec[D];
    __shared__ float sv[32];
    __shared__ float spred[4][32];
    __shared__ float so[4][32];

    float* sh = state + (size_t)h * D * D;
    float s_reg[QTR];
    #pragma unroll
    for (unsigned int i = 0u; i < QTR; ++i) {
        s_reg[i] = sh[(row0 + i) * D + j];
    }

    for (unsigned int t = 0u; t < batch; ++t) {
        size_t base = (size_t)t * total_dim + (size_t)h * D;
        sq[tid] = __ldg(&q[base + tid]);
        sk[tid] = __ldg(&k[base + tid]);
        sdec[tid] = __ldg(&dec[base + tid]);
        if (tid < 32u) sv[tid] = __ldg(&v[base + col0 + tid]);
        float beta = __ldg(&beta_buf[(size_t)t * num_heads + h]);
        __syncthreads();

        float p_pred = 0.0f;
        #pragma unroll
        for (unsigned int i = 0u; i < QTR; ++i) {
            float val = s_reg[i] * sdec[row0 + i];
            s_reg[i] = val;
            p_pred = fmaf(sk[row0 + i], val, p_pred);
        }
        spred[qtr][lane] = p_pred;
        __syncthreads();

        float pred = (spred[0][lane] + spred[1][lane]) + (spred[2][lane] + spred[3][lane]);
        float delta_j = beta * (sv[lane] - pred);

        float p_o = 0.0f;
        #pragma unroll
        for (unsigned int i = 0u; i < QTR; ++i) {
            float val = fmaf(sk[row0 + i], delta_j, s_reg[i]);
            s_reg[i] = val;
            p_o = fmaf(sq[row0 + i], val, p_o);
        }
        so[qtr][lane] = p_o;
        __syncthreads();

        if (qtr == 0u) {
            out_raw[base + j] = (so[0][lane] + so[1][lane]) + (so[2][lane] + so[3][lane]);
        }
        if (state_snaps != nullptr) {
            float* snap_h = state_snaps + ((size_t)t * num_heads + h) * (D * D);
            #pragma unroll
            for (unsigned int i = 0u; i < QTR; ++i) {
                snap_h[(row0 + i) * D + j] = s_reg[i];
            }
        }
    }

    #pragma unroll
    for (unsigned int i = 0u; i < QTR; ++i) {
        sh[(row0 + i) * D + j] = s_reg[i];
    }
}

// Parallel KDA `d=128` output RMSNorm + sigmoid gate in place.
// Grid: (num_heads, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_kda_post_d128(
    float* __restrict__ out,
    const float* __restrict__ g_out,
    const unsigned short* __restrict__ o_norm_bf16,
    unsigned int num_heads,
    float rms_norm_eps
) {
    unsigned int h = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int j = threadIdx.x;
    size_t base = ((size_t)t * num_heads + h) * 128u;

    __shared__ float sred[4];
    float oj = out[base + j];
    float osq = l3_warp_sum(oj * oj);
    if ((j & 31u) == 0u) sred[j >> 5] = osq;
    __syncthreads();

    float ot = (sred[0] + sred[1]) + (sred[2] + sred[3]);
    float inv = rsqrtf(ot / 128.0f + rms_norm_eps);
    out[base + j] = (oj * inv * l3_bf16_to_f32(__ldg(&o_norm_bf16[j]))) * l3_sigmoid(g_out[base + j]);
}

// ============================================================================
// 12. Blackwell sm_121a NVFP4 Block-Scaled Tensor Core MoE (`m16n8k64`)
// ============================================================================

#define L3_NVFP4_VECS 64
#define L3_NVFP4_JOB_WORDS (2 + 2 * L3_NVFP4_VECS)
#define L3_NVFP4_SROW 12

__device__ __forceinline__ void l3_cp_async_16(void* dst_smem, const void* src_gmem, bool pred) {
    unsigned int dst = static_cast<unsigned int>(__cvta_generic_to_shared(dst_smem));
    unsigned int src_size = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src_gmem), "r"(src_size)
                 : "memory");
}

__device__ __forceinline__ void l3_cp_async_4(void* dst_smem, const void* src_gmem, bool pred) {
    unsigned int dst = static_cast<unsigned int>(__cvta_generic_to_shared(dst_smem));
    unsigned int src_size = pred ? 4u : 0u;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src_gmem), "r"(src_size)
                 : "memory");
}

__device__ __forceinline__ void l3_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void l3_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void l3_mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1, unsigned int sa, unsigned int sb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb)
    );
}

__device__ __forceinline__ unsigned char l3_f32_to_ue4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7eu;
    unsigned int bits = __float_as_uint(v);
    int exp = (int)((bits >> 23) & 0xffu) - 127;
    unsigned int mant = bits & 0x7fffffu;
    if (exp < -9) return 0u;
    if (exp < -6) {
        unsigned int full = 0x800000u | mant;
        int shift = -6 - exp + 20;
        unsigned int half = 1u << (shift - 1);
        unsigned int rem = full & ((1u << shift) - 1u);
        unsigned int q = full >> shift;
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return (unsigned char)q;
    }
    int e4 = exp + 7;
    unsigned int q = mant >> 20;
    unsigned int rem = mant & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) {
        if (++q == 8u) {
            q = 0u;
            ++e4;
        }
    }
    if (e4 > 15 || (e4 == 15 && q >= 7u)) return 0x7eu;
    return (unsigned char)((e4 << 3) | q);
}

__device__ __forceinline__ unsigned char l3_f32_to_e2m1_nib(float v) {
    unsigned int sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    unsigned int c;
    if (a < 0.25f) c = 0u;
    else if (a <= 0.75f) c = 1u;
    else if (a < 1.25f) c = 2u;
    else if (a <= 1.75f) c = 3u;
    else if (a < 2.5f) c = 4u;
    else if (a <= 3.5f) c = 5u;
    else if (a < 5.0f) c = 6u;
    else c = 7u;
    return (unsigned char)(sign | c);
}

__device__ __forceinline__ float l3_nvfp4_quant_blk16_res(
    float vals[16], float bmax, float gscale, unsigned char* out_scale, unsigned long long* out_code
) {
    unsigned char sb_byte = l3_f32_to_ue4m3(bmax / (6.0f * gscale));
    *out_scale = sb_byte;
    float sb = l3_e4m3_to_f32(sb_byte) * gscale;
    float inv = (sb > 0.0f) ? (1.0f / sb) : 0.0f;
    unsigned long long packed = 0ull;
    float rmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        unsigned char nib = l3_f32_to_e2m1_nib(vals[i] * inv);
        packed |= ((unsigned long long)nib) << (4 * i);
        unsigned int mag = nib & 7u;
        float dv = (mag == 0u) ? 0.0f : (mag == 1u) ? 0.5f : (mag == 2u) ? 1.0f : (mag == 3u) ? 1.5f
                 : (mag == 4u) ? 2.0f : (mag == 5u) ? 3.0f : (mag == 6u) ? 4.0f : 6.0f;
        if (nib & 8u) dv = -dv;
        float res = vals[i] - dv * sb;
        vals[i] = res;
        float ar = fabsf(res);
        if (ar > rmax) rmax = ar;
    }
    *out_code = packed;
    return rmax;
}

__device__ __forceinline__ void l3_nvfp4_quant_blk16_final(
    const float vals[16], float rmax, float gscale, unsigned char* out_scale, unsigned long long* out_code
) {
    unsigned char sb_byte = l3_f32_to_ue4m3(rmax / (6.0f * gscale));
    *out_scale = sb_byte;
    float sb = l3_e4m3_to_f32(sb_byte) * gscale;
    float inv = (sb > 0.0f) ? (1.0f / sb) : 0.0f;
    unsigned long long packed = 0ull;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        unsigned char nib = l3_f32_to_e2m1_nib(vals[i] * inv);
        packed |= ((unsigned long long)nib) << (4 * i);
    }
    *out_code = packed;
}

// Indirect 3-piece residual NVFP4 activation quantizer (`cols <= 4096`, `cols % 64 == 0`).
// Reads active vector count from `d_n_vecs` (if non-null) while keeping piece stride fixed at `max_vecs`.
// Grid: (max_vecs, 1, 1), Block: (min(256, max(32, (cols/16) rounded to 32)), 1, 1)
extern "C" __global__ void l3_nvfp4_quantize_acts_3p(
    const float* __restrict__ x,
    unsigned char* __restrict__ codes,
    unsigned char* __restrict__ scales,
    float* __restrict__ global_scales,
    unsigned int max_vecs,
    const unsigned int* __restrict__ d_n_vecs,
    unsigned int cols
) {
    unsigned int v = blockIdx.x;
    unsigned int active_vecs = (d_n_vecs != nullptr) ? d_n_vecs[0] : max_vecs;
    if (v >= active_vecs) return;

    __shared__ float smax[8];
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int n_warps = blockDim.x >> 5;
    unsigned int blocks = cols >> 4;
    size_t piece_code_stride = (size_t)max_vecs * (cols >> 1);
    size_t piece_scale_stride = (size_t)max_vecs * blocks;
    const float* xv = x + (size_t)v * cols;

    float vals[16];
    float bmax = 0.0f;
    bool live = tid < blocks;
    if (live) {
        const float4* xb = reinterpret_cast<const float4*>(xv + 16u * tid);
        float4 f0 = __ldg(&xb[0]), f1 = __ldg(&xb[1]), f2 = __ldg(&xb[2]), f3 = __ldg(&xb[3]);
        vals[0] = f0.x; vals[1] = f0.y; vals[2] = f0.z; vals[3] = f0.w;
        vals[4] = f1.x; vals[5] = f1.y; vals[6] = f1.z; vals[7] = f1.w;
        vals[8] = f2.x; vals[9] = f2.y; vals[10] = f2.z; vals[11] = f2.w;
        vals[12] = f3.x; vals[13] = f3.y; vals[14] = f3.z; vals[15] = f3.w;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(vals[i]);
            if (a > bmax) bmax = a;
        }
    }
    float wmax = bmax;
    for (int o = 16; o > 0; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
    if (lane == 0u) smax[warp] = wmax;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) m = fmaxf(m, smax[w]);
        float g0 = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 1.0f;
        smax[0] = g0;
        global_scales[2u * (size_t)v] = g0;
    }
    __syncthreads();
    float g0 = smax[0];

    float rmax = 0.0f;
    if (live) {
        unsigned long long* code0 = reinterpret_cast<unsigned long long*>(codes + (size_t)v * (cols >> 1)) + tid;
        unsigned char* scale0 = scales + (size_t)v * blocks + tid;
        rmax = l3_nvfp4_quant_blk16_res(vals, bmax, g0, scale0, code0);
    }
    float wrmax = rmax;
    for (int o = 16; o > 0; o >>= 1) wrmax = fmaxf(wrmax, __shfl_xor_sync(0xffffffffu, wrmax, o));
    if (lane == 0u) smax[warp] = wrmax;
    __syncthreads();
    if (tid == 0u) {
        float m1 = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) m1 = fmaxf(m1, smax[w]);
        float g1 = (m1 > 0.0f) ? (m1 / (6.0f * 448.0f)) : 1.0f;
        smax[0] = g1;
        global_scales[2u * (size_t)v + 1u] = g1;
    }
    __syncthreads();
    float g1 = smax[0];

    if (live) {
        unsigned long long* code1 =
            reinterpret_cast<unsigned long long*>(codes + piece_code_stride + (size_t)v * (cols >> 1)) + tid;
        unsigned char* scale1 = scales + piece_scale_stride + (size_t)v * blocks + tid;
        float rmax2 = l3_nvfp4_quant_blk16_res(vals, rmax, g1, scale1, code1);
        unsigned long long* code2 =
            reinterpret_cast<unsigned long long*>(codes + 2u * piece_code_stride + (size_t)v * (cols >> 1)) + tid;
        unsigned char* scale2 = scales + 2u * piece_scale_stride + (size_t)v * blocks + tid;
        l3_nvfp4_quant_blk16_final(vals, rmax2, g1, scale2, code2);
    }
}

// Groups local routed `(tok, slot)` hits into up-to-64-token Tensor Core jobs (`local_exp_count <= 512`),
// assigning compact local slot IDs `0..local_hits` so `moe_act` and its activation quantization skip
// all remote-rank slots.
// Job record layout (`L3_NVFP4_JOB_WORDS = 130` u32s):
//   [0] = local_e, [1] = count (1..=64), [2..66] = token_ids, [66..130] = local_slot_ids.
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_moe_build_jobs64(
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    unsigned int* __restrict__ jobs,
    unsigned int* __restrict__ lslot_tok,
    float* __restrict__ lslot_wt,
    unsigned int* __restrict__ d_num_jobs,
    unsigned int* __restrict__ d_local_hits,
    unsigned int batch,
    unsigned int top_k,
    unsigned int local_exp_start,
    unsigned int local_exp_count
) {
    __shared__ unsigned int s_cnt[512];
    __shared__ unsigned int s_job_base[512];
    __shared__ unsigned int s_hit_base[512];
    __shared__ unsigned int s_pos[512];

    unsigned int tid = threadIdx.x;
    for (unsigned int e = tid; e < local_exp_count; e += 256u) {
        s_cnt[e] = 0u;
        s_pos[e] = 0u;
    }
    __syncthreads();

    unsigned int total_slots = batch * top_k;
    for (unsigned int idx = tid; idx < total_slots; idx += 256u) {
        unsigned int eid = expert_ids[idx];
        unsigned int le = 0u;
        if (l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) {
            atomicAdd(&s_cnt[le], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        unsigned int nj = 0u;
        unsigned int nh = 0u;
        for (unsigned int e = 0u; e < local_exp_count; ++e) {
            s_job_base[e] = nj;
            s_hit_base[e] = nh;
            unsigned int c = s_cnt[e];
            if (c > 0u) {
                nj += (c + 63u) >> 6;
                nh += c;
            }
        }
        d_num_jobs[0] = nj;
        d_local_hits[0] = nh;
    }
    __syncthreads();

    for (unsigned int e = tid; e < local_exp_count; e += 256u) {
        unsigned int c = s_cnt[e];
        if (c == 0u) continue;
        unsigned int nj_e = (c + 63u) >> 6;
        unsigned int jb = s_job_base[e];
        for (unsigned int k = 0u; k < nj_e; ++k) {
            unsigned int rem = c - k * 64u;
            unsigned int len = (rem > 64u) ? 64u : rem;
            unsigned int* rec = jobs + (size_t)(jb + k) * L3_NVFP4_JOB_WORDS;
            rec[0] = e;
            rec[1] = len;
        }
    }
    __syncthreads();

    for (unsigned int idx = tid; idx < total_slots; idx += 256u) {
        unsigned int eid = expert_ids[idx];
        unsigned int le = 0u;
        if (l3_expert_to_local(eid, local_exp_start, local_exp_count, le)) {
            unsigned int off = atomicAdd(&s_pos[le], 1u);
            unsigned int jid = s_job_base[le] + (off >> 6);
            unsigned int in_job = off & 63u;
            unsigned int ls = s_hit_base[le] + off;
            unsigned int tok = idx / top_k;
            unsigned int* rec = jobs + (size_t)jid * L3_NVFP4_JOB_WORDS;
            rec[2u + in_job] = tok;
            rec[2u + L3_NVFP4_VECS + in_job] = ls;
            lslot_tok[ls] = tok;
            lslot_wt[ls] = expert_weights[idx];
        }
    }
}

struct L3Nvfp4GateUpStage {
    unsigned int a_codes[2][64][L3_NVFP4_SROW];
    unsigned int a_scales[2][64];
    unsigned int b_codes[3][64][L3_NVFP4_SROW];
    unsigned int b_scales[3][64];
};
struct L3Nvfp4GateUpEpi {
    float gate[32][68];
    float up[32][68];
};
union L3Nvfp4GateUpSmem {
    L3Nvfp4GateUpStage st[2];
    L3Nvfp4GateUpEpi epi;
};

template <unsigned int HALF>
__device__ __forceinline__ void l3_nvfp4_gate_up_epi_half(
    L3Nvfp4GateUpEpi& epi, const float d_hi[8][4], const float d_lo[8][4],
    const float s_g0[64], const float s_g1[64], const unsigned int s_lslots[64],
    float* gated, unsigned int inter, unsigned int m_tile, unsigned int count,
    unsigned int n_tiles, unsigned int is_up, unsigned int r0_smem, unsigned int r1_smem,
    unsigned int t, unsigned int tid, float s2, float limit
) {
    constexpr unsigned int n_start = HALF * 32u;
    constexpr unsigned int nt_lo = HALF * 4u;
    unsigned int n_end = (count < (n_start + 32u)) ? count : (n_start + 32u);
    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
    float (*dst)[68] = is_up ? epi.up : epi.gate;
    #pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        unsigned int nt = nt_lo + k;
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < n_end) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                dst[col0 - n_start][r0_smem] = (d_hi[nt][0] * g0 + d_lo[nt][0] * g1) * s2;
                dst[col0 - n_start][r1_smem] = (d_hi[nt][2] * g0 + d_lo[nt][2] * g1) * s2;
            }
            if (col1 < n_end) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                dst[col1 - n_start][r0_smem] = (d_hi[nt][1] * g0 + d_lo[nt][1] * g1) * s2;
                dst[col1 - n_start][r1_smem] = (d_hi[nt][3] * g0 + d_lo[nt][3] * g1) * s2;
            }
        }
    }
    __syncthreads();

    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    unsigned int local_cnt = n_end - n_start;
    for (unsigned int ln = tid >> 4; ln < local_cnt; ln += 16u) {
        size_t ls = s_lslots[n_start + ln];
        float4 gv = *reinterpret_cast<const float4*>(&epi.gate[ln][r_vec]);
        float4 uv = *reinterpret_cast<const float4*>(&epi.up[ln][r_vec]);
        float g0 = l3_silu(gv.x), g1 = l3_silu(gv.y), g2 = l3_silu(gv.z), g3 = l3_silu(gv.w);
        float u0 = uv.x, u1 = uv.y, u2 = uv.z, u3 = uv.w;
        if (limit > 0.0f) {
            g0 = fminf(g0, limit); u0 = fmaxf(-limit, fminf(limit, u0));
            g1 = fminf(g1, limit); u1 = fmaxf(-limit, fminf(limit, u1));
            g2 = fminf(g2, limit); u2 = fmaxf(-limit, fminf(limit, u2));
            g3 = fminf(g3, limit); u3 = fmaxf(-limit, fminf(limit, u3));
        }
        float4 out_v = make_float4(g0 * u0, g1 * u1, g2 * u2, g3 * u3);
        *reinterpret_cast<float4*>(gated + ls * inter + row_base) = out_v;
    }
}

// 2-stage cp.async Blackwell `m16n8k64` NVFP4 Tensor Core grouped gate+up+clamped-SwiGLU.
// Requires `inter % 64 == 0` and `cols % 64 == 0`.
// Grid: (max_jobs * (inter / 64), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_moe_nvfp4_tc_gate_up_swiglu(
    const unsigned char* __restrict__ gate_codes,
    const unsigned char* __restrict__ gate_scales,
    const float* __restrict__ gate_scale2,
    const unsigned char* __restrict__ up_codes,
    const unsigned char* __restrict__ up_scales,
    const float* __restrict__ up_scale2,
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales,
    const float* __restrict__ act_gscales,
    const unsigned int* __restrict__ jobs,
    const unsigned int* __restrict__ d_num_jobs,
    float* __restrict__ gated,
    unsigned int inter,
    unsigned int cols,
    unsigned int n_vecs,
    float limit
) {
    unsigned int strips64 = inter >> 6;
    unsigned int job = blockIdx.x / strips64;
    if (job >= d_num_jobs[0]) return;
    unsigned int m_tile = blockIdx.x % strips64;

    __shared__ __align__(16) L3Nvfp4GateUpSmem smem;
    __shared__ unsigned int s_toks[64];
    __shared__ unsigned int s_lslots[64];
    __shared__ float s_g0[64];
    __shared__ float s_g1[64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int m_warp = warp >> 1;
    unsigned int is_up = warp & 1u;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    const unsigned int* rec = jobs + (size_t)job * L3_NVFP4_JOB_WORDS;
    unsigned int e = rec[0];
    unsigned int count = rec[1];
    unsigned int n_tiles = (count + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    if (tid < 64u) {
        bool live = tid < count;
        unsigned int tok = live ? rec[2u + tid] : 0u;
        s_toks[tid] = tok;
        s_lslots[tid] = live ? rec[2u + L3_NVFP4_VECS + tid] : 0u;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tok] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tok + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t expert_code_stride = (size_t)inter * code_row_stride;
    size_t expert_scale_stride = (size_t)inter * scale_row_stride;
    size_t piece_code_stride = (size_t)n_vecs * code_row_stride;
    size_t piece_scale_stride = (size_t)n_vecs * scale_row_stride;

    size_t m_code_off = (size_t)e * expert_code_stride + (size_t)(m_tile * 64u) * code_row_stride;
    size_t m_scale_off = (size_t)e * expert_scale_stride + (size_t)(m_tile * 64u) * scale_row_stride;
    const unsigned char* gc_base = gate_codes + m_code_off;
    const unsigned char* gs_base = gate_scales + m_scale_off;
    const unsigned char* uc_base = up_codes + m_code_off;
    const unsigned char* us_base = up_scales + m_scale_off;

    unsigned int am = tid >> 7;
    unsigned int ar = (tid >> 1) & 63u;
    unsigned int ah = tid & 1u;
    const unsigned char* a_row_ptr = ((am == 0u) ? gc_base : uc_base) + (size_t)ar * code_row_stride + ah * 16u;

    unsigned int bp = tid >> 7;
    unsigned int bn_ld = (tid >> 1) & 63u;
    unsigned int bh = tid & 1u;
    bool b_in_active = bn_ld < active_n;
    bool b_live = bn_ld < count;
    const unsigned char* b_row_ptr =
        act_codes + (size_t)bp * piece_code_stride + (size_t)s_toks[bn_ld] * code_row_stride + bh * 16u;

    unsigned int sc_grp = tid >> 6;
    unsigned int sc_idx = tid & 63u;
    const unsigned char* sc_ptr = nullptr;
    bool sc_need = true;
    bool sc_live = true;
    if (sc_grp == 0u) {
        sc_ptr = gs_base + (size_t)sc_idx * scale_row_stride;
    } else if (sc_grp == 1u) {
        sc_ptr = us_base + (size_t)sc_idx * scale_row_stride;
    } else {
        unsigned int sp = sc_grp - 2u;
        sc_need = sc_idx < active_n;
        sc_live = sc_idx < count;
        sc_ptr = act_scales + (size_t)sp * piece_scale_stride + (size_t)s_toks[sc_idx] * scale_row_stride;
    }

    const unsigned char* bs2_ptr =
        (tid < 64u) ? (act_scales + 2u * piece_scale_stride + (size_t)s_toks[tid] * scale_row_stride) : nullptr;
    bool bs2_need = tid < active_n;
    bool bs2_live = tid < count;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 32u;
        size_t soff = (size_t)kt * 4u;
        l3_cp_async_16(&smem.st[st_idx].a_codes[am][ar][ah * 4u], a_row_ptr + coff, true);
        if (b_in_active) {
            l3_cp_async_16(&smem.st[st_idx].b_codes[bp][bn_ld][bh * 4u], b_row_ptr + coff, b_live);
            if (bp == 0u) {
                l3_cp_async_16(&smem.st[st_idx].b_codes[2][bn_ld][bh * 4u],
                               b_row_ptr + 2u * piece_code_stride + coff, b_live);
            }
        }
        if (sc_need) {
            unsigned int* sc_dst = (sc_grp < 2u) ? &smem.st[st_idx].a_scales[sc_grp][sc_idx]
                                                 : &smem.st[st_idx].b_scales[sc_grp - 2u][sc_idx];
            l3_cp_async_4(sc_dst, sc_ptr + soff, sc_live);
        }
        if (tid < 64u && bs2_need) {
            l3_cp_async_4(&smem.st[st_idx].b_scales[2][tid], bs2_ptr + soff, bs2_live);
        }
        l3_cp_async_commit();
    };

    float d_hi[8][4], d_lo[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        d_hi[nt][0] = 0.0f; d_hi[nt][1] = 0.0f; d_hi[nt][2] = 0.0f; d_hi[nt][3] = 0.0f;
        d_lo[nt][0] = 0.0f; d_lo[nt][1] = 0.0f; d_lo[nt][2] = 0.0f; d_lo[nt][3] = 0.0f;
    }

    unsigned int k_tiles = cols >> 6;
    load_stage(0u, 0u);
    unsigned int r0_smem = m_warp * 16u + g;
    unsigned int r1_smem = r0_smem + 8u;

    for (unsigned int kt = 0u; kt < k_tiles; ++kt) {
        unsigned int cur = kt & 1u;
        if (kt + 1u < k_tiles) {
            load_stage(cur ^ 1u, kt + 1u);
            l3_cp_async_wait<1>();
        } else {
            l3_cp_async_wait<0>();
        }
        __syncthreads();

        unsigned int a0 = smem.st[cur].a_codes[is_up][r0_smem][t];
        unsigned int a1 = smem.st[cur].a_codes[is_up][r1_smem][t];
        unsigned int a2 = smem.st[cur].a_codes[is_up][r0_smem][4u + t];
        unsigned int a3 = smem.st[cur].a_codes[is_up][r1_smem][4u + t];
        unsigned int sa = (t == 0u) ? smem.st[cur].a_scales[is_up][r0_smem]
                        : ((t == 1u) ? smem.st[cur].a_scales[is_up][r1_smem] : 0u);

        #pragma unroll
        for (unsigned int nt = 0u; nt < 8u; ++nt) {
            if (nt < n_tiles) {
                unsigned int bn = nt * 8u + g;
                unsigned int b0 = smem.st[cur].b_codes[0][bn][t];
                unsigned int b1 = smem.st[cur].b_codes[0][bn][4u + t];
                unsigned int sb = (t == 0u) ? smem.st[cur].b_scales[0][bn] : 0u;
                l3_mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1, sa, sb);

                unsigned int b0_1 = smem.st[cur].b_codes[1][bn][t];
                unsigned int b1_1 = smem.st[cur].b_codes[1][bn][4u + t];
                unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn] : 0u;
                l3_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_1, b1_1, sa, sb_1);

                unsigned int b0_2 = smem.st[cur].b_codes[2][bn][t];
                unsigned int b1_2 = smem.st[cur].b_codes[2][bn][4u + t];
                unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn] : 0u;
                l3_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_2, b1_2, sa, sb_2);
            }
        }
        __syncthreads();
    }

    float s2 = is_up ? up_scale2[e] : gate_scale2[e];
    l3_nvfp4_gate_up_epi_half<0u>(smem.epi, d_hi, d_lo, s_g0, s_g1, s_lslots, gated, inter, m_tile, count, n_tiles,
                                  is_up, r0_smem, r1_smem, t, tid, s2, limit);
    if (count > 32u) {
        __syncthreads();
        l3_nvfp4_gate_up_epi_half<1u>(smem.epi, d_hi, d_lo, s_g0, s_g1, s_lslots, gated, inter, m_tile, count, n_tiles,
                                      is_up, r0_smem, r1_smem, t, tid, s2, limit);
    }
}

struct L3Nvfp4DownStage {
    unsigned int a_codes[64][L3_NVFP4_SROW];
    unsigned int a_scales[64];
    unsigned int b_codes[3][64][L3_NVFP4_SROW];
    unsigned int b_scales[3][64];
};
union L3Nvfp4DownSmem {
    L3Nvfp4DownStage st[2];
    float epi[64][68];
};

// 2-stage cp.async Blackwell `m16n8k64` NVFP4 Tensor Core grouped down projection with weighted
// `atomicAdd` directly into `mlp_out[tok, hidden]`. Requires `rows % 64 == 0` and `cols % 64 == 0`.
// Grid: (max_jobs * (rows / 64), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_nvfp4_tc_down_accum(
    const unsigned char* __restrict__ down_codes,
    const unsigned char* __restrict__ down_scales,
    const float* __restrict__ down_scale2,
    const unsigned char* __restrict__ gated_codes,
    const unsigned char* __restrict__ gated_scales,
    const float* __restrict__ gated_gscales,
    const unsigned int* __restrict__ jobs,
    const unsigned int* __restrict__ lslot_tok,
    const float* __restrict__ lslot_wt,
    const unsigned int* __restrict__ d_num_jobs,
    float* __restrict__ mlp_out,
    unsigned int rows,
    unsigned int cols,
    unsigned int max_vecs
) {
    unsigned int strips64 = rows >> 6;
    unsigned int job = blockIdx.x / strips64;
    if (job >= d_num_jobs[0]) return;
    unsigned int m_tile = blockIdx.x % strips64;

    __shared__ __align__(16) L3Nvfp4DownSmem smem;
    __shared__ unsigned int s_lslots[64];
    __shared__ unsigned int s_toks[64];
    __shared__ float s_wts[64];
    __shared__ float s_g0[64];
    __shared__ float s_g1[64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    const unsigned int* rec = jobs + (size_t)job * L3_NVFP4_JOB_WORDS;
    unsigned int e = rec[0];
    unsigned int count = rec[1];
    unsigned int n_tiles = (count + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    if (tid < 64u) {
        bool live = tid < count;
        unsigned int ls = live ? rec[2u + L3_NVFP4_VECS + tid] : 0u;
        s_lslots[tid] = ls;
        s_toks[tid] = live ? lslot_tok[ls] : 0u;
        s_wts[tid] = live ? lslot_wt[ls] : 0.0f;
        s_g0[tid] = live ? gated_gscales[2u * (size_t)ls] : 0.0f;
        s_g1[tid] = live ? gated_gscales[2u * (size_t)ls + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t expert_code_stride = (size_t)rows * code_row_stride;
    size_t expert_scale_stride = (size_t)rows * scale_row_stride;
    size_t piece_code_stride = (size_t)max_vecs * code_row_stride;
    size_t piece_scale_stride = (size_t)max_vecs * scale_row_stride;

    const unsigned char* dc_base =
        down_codes + (size_t)e * expert_code_stride + (size_t)(m_tile * 64u) * code_row_stride;
    const unsigned char* ds_base =
        down_scales + (size_t)e * expert_scale_stride + (size_t)(m_tile * 64u) * scale_row_stride;

    unsigned int ar = tid >> 1;
    unsigned int ah = tid & 1u;
    const unsigned char* a_row_ptr = dc_base + (size_t)ar * code_row_stride + ah * 16u;

    unsigned int bn_ld = tid >> 1;
    unsigned int bh = tid & 1u;
    bool b_in_active = bn_ld < active_n;
    bool b_live = bn_ld < count;
    const unsigned char* b0_row_ptr = gated_codes + (size_t)s_lslots[bn_ld] * code_row_stride + bh * 16u;

    unsigned int sc_half = tid >> 6;
    unsigned int sc_idx = tid & 63u;
    bool sc_b_active = sc_idx < active_n;
    bool sc_b_live = sc_idx < count;
    const unsigned char* as_ptr = (sc_half == 0u) ? (ds_base + (size_t)sc_idx * scale_row_stride) : nullptr;
    const unsigned char* bs_ptr =
        gated_scales + (size_t)sc_half * piece_scale_stride + (size_t)s_lslots[sc_idx] * scale_row_stride;
    const unsigned char* bs2_ptr =
        (sc_half == 0u) ? (gated_scales + 2u * piece_scale_stride + (size_t)s_lslots[sc_idx] * scale_row_stride)
                        : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 32u;
        size_t soff = (size_t)kt * 4u;
        l3_cp_async_16(&smem.st[st_idx].a_codes[ar][ah * 4u], a_row_ptr + coff, true);
        if (b_in_active) {
            l3_cp_async_16(&smem.st[st_idx].b_codes[0][bn_ld][bh * 4u], b0_row_ptr + coff, b_live);
            l3_cp_async_16(&smem.st[st_idx].b_codes[1][bn_ld][bh * 4u], b0_row_ptr + piece_code_stride + coff, b_live);
            l3_cp_async_16(&smem.st[st_idx].b_codes[2][bn_ld][bh * 4u], b0_row_ptr + 2u * piece_code_stride + coff, b_live);
        }
        if (sc_half == 0u) {
            l3_cp_async_4(&smem.st[st_idx].a_scales[sc_idx], as_ptr + soff, true);
            if (sc_b_active) {
                l3_cp_async_4(&smem.st[st_idx].b_scales[2][sc_idx], bs2_ptr + soff, sc_b_live);
            }
        }
        if (sc_b_active) {
            l3_cp_async_4(&smem.st[st_idx].b_scales[sc_half][sc_idx], bs_ptr + soff, sc_b_live);
        }
        l3_cp_async_commit();
    };

    float d_hi[8][4], d_lo[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        d_hi[nt][0] = 0.0f; d_hi[nt][1] = 0.0f; d_hi[nt][2] = 0.0f; d_hi[nt][3] = 0.0f;
        d_lo[nt][0] = 0.0f; d_lo[nt][1] = 0.0f; d_lo[nt][2] = 0.0f; d_lo[nt][3] = 0.0f;
    }

    unsigned int k_tiles = cols >> 6;
    load_stage(0u, 0u);
    unsigned int r0_smem = warp * 16u + g;
    unsigned int r1_smem = r0_smem + 8u;

    for (unsigned int kt = 0u; kt < k_tiles; ++kt) {
        unsigned int cur = kt & 1u;
        if (kt + 1u < k_tiles) {
            load_stage(cur ^ 1u, kt + 1u);
            l3_cp_async_wait<1>();
        } else {
            l3_cp_async_wait<0>();
        }
        __syncthreads();

        unsigned int a0 = smem.st[cur].a_codes[r0_smem][t];
        unsigned int a1 = smem.st[cur].a_codes[r1_smem][t];
        unsigned int a2 = smem.st[cur].a_codes[r0_smem][4u + t];
        unsigned int a3 = smem.st[cur].a_codes[r1_smem][4u + t];
        unsigned int sa = (t == 0u) ? smem.st[cur].a_scales[r0_smem]
                        : ((t == 1u) ? smem.st[cur].a_scales[r1_smem] : 0u);

        #pragma unroll
        for (unsigned int nt = 0u; nt < 8u; ++nt) {
            if (nt < n_tiles) {
                unsigned int bn = nt * 8u + g;
                unsigned int b0 = smem.st[cur].b_codes[0][bn][t];
                unsigned int b1 = smem.st[cur].b_codes[0][bn][4u + t];
                unsigned int sb = (t == 0u) ? smem.st[cur].b_scales[0][bn] : 0u;
                l3_mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1, sa, sb);

                unsigned int b0_1 = smem.st[cur].b_codes[1][bn][t];
                unsigned int b1_1 = smem.st[cur].b_codes[1][bn][4u + t];
                unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn] : 0u;
                l3_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_1, b1_1, sa, sb_1);

                unsigned int b0_2 = smem.st[cur].b_codes[2][bn][t];
                unsigned int b1_2 = smem.st[cur].b_codes[2][bn][4u + t];
                unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn] : 0u;
                l3_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_2, b1_2, sa, sb_2);
            }
        }
        __syncthreads();
    }

    float ds2 = down_scale2[e];
    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
    #pragma unroll
    for (unsigned int nt = 0u; nt < 8u; ++nt) {
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < count) {
                float wt = s_wts[col0] * ds2;
                float g0 = s_g0[col0], g1 = s_g1[col0];
                smem.epi[col0][r0_smem] = (d_hi[nt][0] * g0 + d_lo[nt][0] * g1) * wt;
                smem.epi[col0][r1_smem] = (d_hi[nt][2] * g0 + d_lo[nt][2] * g1) * wt;
            }
            if (col1 < count) {
                float wt = s_wts[col1] * ds2;
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.epi[col1][r0_smem] = (d_hi[nt][1] * g0 + d_lo[nt][1] * g1) * wt;
                smem.epi[col1][r1_smem] = (d_hi[nt][3] * g0 + d_lo[nt][3] * g1) * wt;
            }
        }
    }
    __syncthreads();

    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    for (unsigned int n = tid >> 4; n < count; n += 8u) {
        float* dst = mlp_out + (size_t)s_toks[n] * rows + row_base;
        float4 v = *reinterpret_cast<const float4*>(&smem.epi[n][r_vec]);
        atomicAdd(&dst[0], v.x);
        atomicAdd(&dst[1], v.y);
        atomicAdd(&dst[2], v.z);
        atomicAdd(&dst[3], v.w);
    }
}

// ============================================================================
// 13. Full-Cacheline (128B/row, K=256) Blackwell NVFP4 TC MoE (`~220 GB/s`)
// ============================================================================

struct L3Nvfp4GuK256Main {
    unsigned int a_codes[2][2][32][32]; // 2 stages x (gate,up) x 32 rows x 128B = 16,384 B
    unsigned int a_scales[2][2][32][4]; // 2 stages x (gate,up) x 32 rows x 16B  =  2,048 B
    unsigned int b_codes[3][64][32];    // 3 pieces x 64 toks x 128B             = 24,576 B
    unsigned int b_scales[3][64][4];    // 3 pieces x 64 toks x 16B              =  3,072 B
};
struct L3Nvfp4GuK256Epi {
    float gate[64][36];
    float up[64][36];
};
union L3Nvfp4GuK256Smem {
    L3Nvfp4GuK256Main main;
    L3Nvfp4GuK256Epi epi;
};

// Full-cacheline `K=256` (`128 B/row` contiguous `cp.async.cg`) Blackwell `m16n8k64` NVFP4 TC
// grouped gate + up + clamped SwiGLU (`M=32, N<=64, K=256`, 4 warps = 128 threads).
// Requires `inter % 32 == 0` and `cols % 256 == 0`.
// Grid: (max_jobs * (inter / 32), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_nvfp4_tc_gate_up_swiglu_k256(
    const unsigned char* __restrict__ gate_codes,
    const unsigned char* __restrict__ gate_scales,
    const float* __restrict__ gate_scale2,
    const unsigned char* __restrict__ up_codes,
    const unsigned char* __restrict__ up_scales,
    const float* __restrict__ up_scale2,
    const unsigned char* __restrict__ act_codes,
    const unsigned char* __restrict__ act_scales,
    const float* __restrict__ act_gscales,
    const unsigned int* __restrict__ jobs,
    const unsigned int* __restrict__ d_num_jobs,
    float* __restrict__ gated,
    unsigned int inter,
    unsigned int cols,
    unsigned int n_vecs,
    float limit
) {
    unsigned int strips32 = inter >> 5;
    unsigned int job = blockIdx.x / strips32;
    if (job >= d_num_jobs[0]) return;
    unsigned int m_tile = blockIdx.x % strips32;

    __shared__ __align__(16) L3Nvfp4GuK256Smem smem;
    __shared__ unsigned int s_toks[64];
    __shared__ unsigned int s_lslots[64];
    __shared__ float s_g0[64];
    __shared__ float s_g1[64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int m_warp = warp >> 1;
    unsigned int is_up = warp & 1u;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    const unsigned int* rec = jobs + (size_t)job * L3_NVFP4_JOB_WORDS;
    unsigned int e = rec[0];
    unsigned int count = rec[1];
    unsigned int n_tiles = (count + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    if (tid < 64u) {
        bool live = tid < count;
        unsigned int tok = live ? rec[2u + tid] : 0u;
        s_toks[tid] = tok;
        s_lslots[tid] = live ? rec[2u + L3_NVFP4_VECS + tid] : 0u;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tok] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tok + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t m_code_off = (size_t)e * (size_t)inter * code_row_stride + (size_t)(m_tile * 32u) * code_row_stride;
    size_t m_scale_off = (size_t)e * (size_t)inter * scale_row_stride + (size_t)(m_tile * 32u) * scale_row_stride;
    const unsigned char* gc_base = gate_codes + m_code_off;
    const unsigned char* gs_base = gate_scales + m_scale_off;
    const unsigned char* uc_base = up_codes + m_code_off;
    const unsigned char* us_base = up_scales + m_scale_off;
    size_t piece_code_stride = (size_t)n_vecs * code_row_stride;
    size_t piece_scale_stride = (size_t)n_vecs * scale_row_stride;

    unsigned int r_lo = tid >> 3;
    unsigned int c8 = tid & 7u;
    auto load_a = [&](unsigned int st, unsigned int kt) {
        size_t coff = (size_t)kt * 128u;
        size_t soff = (size_t)kt * 16u;
        l3_cp_async_16(&smem.main.a_codes[st][0][r_lo][c8 * 4u],
                       gc_base + (size_t)r_lo * code_row_stride + coff + c8 * 16u, true);
        l3_cp_async_16(&smem.main.a_codes[st][0][r_lo + 16u][c8 * 4u],
                       gc_base + (size_t)(r_lo + 16u) * code_row_stride + coff + c8 * 16u, true);
        l3_cp_async_16(&smem.main.a_codes[st][1][r_lo][c8 * 4u],
                       uc_base + (size_t)r_lo * code_row_stride + coff + c8 * 16u, true);
        l3_cp_async_16(&smem.main.a_codes[st][1][r_lo + 16u][c8 * 4u],
                       uc_base + (size_t)(r_lo + 16u) * code_row_stride + coff + c8 * 16u, true);
        if (tid < 64u) {
            unsigned int sr = tid & 31u;
            unsigned int sm = tid >> 5;
            const unsigned char* sp = (sm == 0u ? gs_base : us_base) + (size_t)sr * scale_row_stride + soff;
            l3_cp_async_16(&smem.main.a_scales[st][sm][sr][0], sp, true);
        }
        l3_cp_async_commit();
    };
    auto load_b = [&](unsigned int kt) {
        size_t coff = (size_t)kt * 128u;
        size_t soff = (size_t)kt * 16u;
        for (unsigned int nb = r_lo; nb < active_n; nb += 16u) {
            bool live = nb < count;
            size_t tok_c = (size_t)s_toks[nb] * code_row_stride + coff + c8 * 16u;
            l3_cp_async_16(&smem.main.b_codes[0][nb][c8 * 4u], act_codes + tok_c, live);
            l3_cp_async_16(&smem.main.b_codes[1][nb][c8 * 4u], act_codes + piece_code_stride + tok_c, live);
            l3_cp_async_16(&smem.main.b_codes[2][nb][c8 * 4u], act_codes + 2u * piece_code_stride + tok_c, live);
        }
        if (tid < active_n) {
            bool live = tid < count;
            size_t tok_s = (size_t)s_toks[tid] * scale_row_stride + soff;
            l3_cp_async_16(&smem.main.b_scales[0][tid][0], act_scales + tok_s, live);
            l3_cp_async_16(&smem.main.b_scales[1][tid][0], act_scales + piece_scale_stride + tok_s, live);
            l3_cp_async_16(&smem.main.b_scales[2][tid][0], act_scales + 2u * piece_scale_stride + tok_s, live);
        }
        l3_cp_async_commit();
    };

    float d_hi[8][4], d_lo[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        d_hi[nt][0] = 0.0f; d_hi[nt][1] = 0.0f; d_hi[nt][2] = 0.0f; d_hi[nt][3] = 0.0f;
        d_lo[nt][0] = 0.0f; d_lo[nt][1] = 0.0f; d_lo[nt][2] = 0.0f; d_lo[nt][3] = 0.0f;
    }

    unsigned int k_tiles = cols >> 8;
    load_a(0u, 0u);
    unsigned int r0_smem = m_warp * 16u + g;
    unsigned int r1_smem = r0_smem + 8u;

    for (unsigned int kt = 0u; kt < k_tiles; ++kt) {
        unsigned int cur = kt & 1u;
        load_b(kt);
        if (kt + 1u < k_tiles) {
            load_a(cur ^ 1u, kt + 1u);
            l3_cp_async_wait<1>();
        } else {
            l3_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            unsigned int koff = sub * 8u;
            unsigned int a0 = smem.main.a_codes[cur][is_up][r0_smem][koff + t];
            unsigned int a1 = smem.main.a_codes[cur][is_up][r1_smem][koff + t];
            unsigned int a2 = smem.main.a_codes[cur][is_up][r0_smem][koff + 4u + t];
            unsigned int a3 = smem.main.a_codes[cur][is_up][r1_smem][koff + 4u + t];
            unsigned int sa = (t == 0u) ? smem.main.a_scales[cur][is_up][r0_smem][sub]
                            : ((t == 1u) ? smem.main.a_scales[cur][is_up][r1_smem][sub] : 0u);
            #pragma unroll
            for (unsigned int nt = 0u; nt < 8u; ++nt) {
                if (nt < n_tiles) {
                    unsigned int bn = nt * 8u + g;
                    unsigned int b0 = smem.main.b_codes[0][bn][koff + t];
                    unsigned int b1 = smem.main.b_codes[0][bn][koff + 4u + t];
                    unsigned int sb = (t == 0u) ? smem.main.b_scales[0][bn][sub] : 0u;
                    l3_mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1, sa, sb);

                    b0 = smem.main.b_codes[1][bn][koff + t];
                    b1 = smem.main.b_codes[1][bn][koff + 4u + t];
                    sb = (t == 0u) ? smem.main.b_scales[1][bn][sub] : 0u;
                    l3_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0, b1, sa, sb);

                    b0 = smem.main.b_codes[2][bn][koff + t];
                    b1 = smem.main.b_codes[2][bn][koff + 4u + t];
                    sb = (t == 0u) ? smem.main.b_scales[2][bn][sub] : 0u;
                    l3_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0, b1, sa, sb);
                }
            }
        }
        __syncthreads();
    }

    float s2 = is_up ? up_scale2[e] : gate_scale2[e];
    float (*dst)[36] = is_up ? smem.epi.up : smem.epi.gate;
    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
    #pragma unroll
    for (unsigned int nt = 0u; nt < 8u; ++nt) {
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < count) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                dst[col0][r0_smem] = (d_hi[nt][0] * g0 + d_lo[nt][0] * g1) * s2;
                dst[col0][r1_smem] = (d_hi[nt][2] * g0 + d_lo[nt][2] * g1) * s2;
            }
            if (col1 < count) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                dst[col1][r0_smem] = (d_hi[nt][1] * g0 + d_lo[nt][1] * g1) * s2;
                dst[col1][r1_smem] = (d_hi[nt][3] * g0 + d_lo[nt][3] * g1) * s2;
            }
        }
    }
    __syncthreads();

    unsigned int r_vec = (tid & 7u) * 4u; // 8 float4s = 32 rows
    unsigned int row_base = m_tile * 32u + r_vec;
    for (unsigned int n = tid >> 3; n < count; n += 16u) {
        size_t ls = s_lslots[n];
        float4 gv = *reinterpret_cast<const float4*>(&smem.epi.gate[n][r_vec]);
        float4 uv = *reinterpret_cast<const float4*>(&smem.epi.up[n][r_vec]);
        float g0 = l3_silu(gv.x), g1 = l3_silu(gv.y), g2 = l3_silu(gv.z), g3 = l3_silu(gv.w);
        float u0 = uv.x, u1 = uv.y, u2 = uv.z, u3 = uv.w;
        if (limit > 0.0f) {
            g0 = fminf(g0, limit); u0 = fmaxf(-limit, fminf(limit, u0));
            g1 = fminf(g1, limit); u1 = fmaxf(-limit, fminf(limit, u1));
            g2 = fminf(g2, limit); u2 = fmaxf(-limit, fminf(limit, u2));
            g3 = fminf(g3, limit); u3 = fmaxf(-limit, fminf(limit, u3));
        }
        *reinterpret_cast<float4*>(gated + ls * inter + row_base) = make_float4(g0 * u0, g1 * u1, g2 * u2, g3 * u3);
    }
}

struct L3Nvfp4DownK256Main {
    unsigned int a_codes[2][64][32]; // 2 stages x 64 rows x 128B = 16,384 B
    unsigned int a_scales[2][64][4]; // 2 stages x 64 rows x 16B  =  2,048 B
    unsigned int b_codes[3][64][32]; // 3 pieces x 64 toks x 128B = 24,576 B
    unsigned int b_scales[3][64][4]; // 3 pieces x 64 toks x 16B  =  3,072 B
};
union L3Nvfp4DownK256Smem {
    L3Nvfp4DownK256Main main;
    float epi[64][68];
};

// Full-cacheline `K=256` (`128 B/row` contiguous `cp.async.cg`) Blackwell `m16n8k64` NVFP4 TC
// grouped down projection with weighted `atomicAdd` into `mlp_out[tok, hidden]`.
// Requires `rows % 64 == 0` and `cols % 256 == 0`.
// Grid: (max_jobs * (rows / 64), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_nvfp4_tc_down_accum_k256(
    const unsigned char* __restrict__ down_codes,
    const unsigned char* __restrict__ down_scales,
    const float* __restrict__ down_scale2,
    const unsigned char* __restrict__ gated_codes,
    const unsigned char* __restrict__ gated_scales,
    const float* __restrict__ gated_gscales,
    const unsigned int* __restrict__ jobs,
    const unsigned int* __restrict__ lslot_tok,
    const float* __restrict__ lslot_wt,
    const unsigned int* __restrict__ d_num_jobs,
    float* __restrict__ mlp_out,
    unsigned int rows,
    unsigned int cols,
    unsigned int max_vecs
) {
    unsigned int strips64 = rows >> 6;
    unsigned int job = blockIdx.x / strips64;
    if (job >= d_num_jobs[0]) return;
    unsigned int m_tile = blockIdx.x % strips64;

    __shared__ __align__(16) L3Nvfp4DownK256Smem smem;
    __shared__ unsigned int s_lslots[64];
    __shared__ unsigned int s_toks[64];
    __shared__ float s_wts[64];
    __shared__ float s_g0[64];
    __shared__ float s_g1[64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    const unsigned int* rec = jobs + (size_t)job * L3_NVFP4_JOB_WORDS;
    unsigned int e = rec[0];
    unsigned int count = rec[1];
    unsigned int n_tiles = (count + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    if (tid < 64u) {
        bool live = tid < count;
        unsigned int ls = live ? rec[2u + L3_NVFP4_VECS + tid] : 0u;
        s_lslots[tid] = ls;
        s_toks[tid] = live ? lslot_tok[ls] : 0u;
        s_wts[tid] = live ? lslot_wt[ls] : 0.0f;
        s_g0[tid] = live ? gated_gscales[2u * (size_t)ls] : 0.0f;
        s_g1[tid] = live ? gated_gscales[2u * (size_t)ls + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    const unsigned char* dc_base =
        down_codes + (size_t)e * (size_t)rows * code_row_stride + (size_t)(m_tile * 64u) * code_row_stride;
    const unsigned char* ds_base =
        down_scales + (size_t)e * (size_t)rows * scale_row_stride + (size_t)(m_tile * 64u) * scale_row_stride;
    size_t piece_code_stride = (size_t)max_vecs * code_row_stride;
    size_t piece_scale_stride = (size_t)max_vecs * scale_row_stride;

    unsigned int r_lo = tid >> 3;
    unsigned int c8 = tid & 7u;
    auto load_a = [&](unsigned int st, unsigned int kt) {
        size_t coff = (size_t)kt * 128u;
        size_t soff = (size_t)kt * 16u;
        #pragma unroll
        for (unsigned int rep = 0u; rep < 4u; ++rep) {
            unsigned int r = r_lo + rep * 16u;
            l3_cp_async_16(&smem.main.a_codes[st][r][c8 * 4u],
                           dc_base + (size_t)r * code_row_stride + coff + c8 * 16u, true);
        }
        if (tid < 64u) {
            l3_cp_async_16(&smem.main.a_scales[st][tid][0], ds_base + (size_t)tid * scale_row_stride + soff, true);
        }
        l3_cp_async_commit();
    };
    auto load_b = [&](unsigned int kt) {
        size_t coff = (size_t)kt * 128u;
        size_t soff = (size_t)kt * 16u;
        for (unsigned int nb = r_lo; nb < active_n; nb += 16u) {
            bool live = nb < count;
            size_t ls_c = (size_t)s_lslots[nb] * code_row_stride + coff + c8 * 16u;
            l3_cp_async_16(&smem.main.b_codes[0][nb][c8 * 4u], gated_codes + ls_c, live);
            l3_cp_async_16(&smem.main.b_codes[1][nb][c8 * 4u], gated_codes + piece_code_stride + ls_c, live);
            l3_cp_async_16(&smem.main.b_codes[2][nb][c8 * 4u], gated_codes + 2u * piece_code_stride + ls_c, live);
        }
        if (tid < active_n) {
            bool live = tid < count;
            size_t ls_s = (size_t)s_lslots[tid] * scale_row_stride + soff;
            l3_cp_async_16(&smem.main.b_scales[0][tid][0], gated_scales + ls_s, live);
            l3_cp_async_16(&smem.main.b_scales[1][tid][0], gated_scales + piece_scale_stride + ls_s, live);
            l3_cp_async_16(&smem.main.b_scales[2][tid][0], gated_scales + 2u * piece_scale_stride + ls_s, live);
        }
        l3_cp_async_commit();
    };

    float d_hi[8][4], d_lo[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        d_hi[nt][0] = 0.0f; d_hi[nt][1] = 0.0f; d_hi[nt][2] = 0.0f; d_hi[nt][3] = 0.0f;
        d_lo[nt][0] = 0.0f; d_lo[nt][1] = 0.0f; d_lo[nt][2] = 0.0f; d_lo[nt][3] = 0.0f;
    }

    unsigned int k_tiles = cols >> 8;
    load_a(0u, 0u);
    unsigned int r0_smem = warp * 16u + g;
    unsigned int r1_smem = r0_smem + 8u;

    for (unsigned int kt = 0u; kt < k_tiles; ++kt) {
        unsigned int cur = kt & 1u;
        load_b(kt);
        if (kt + 1u < k_tiles) {
            load_a(cur ^ 1u, kt + 1u);
            l3_cp_async_wait<1>();
        } else {
            l3_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            unsigned int koff = sub * 8u;
            unsigned int a0 = smem.main.a_codes[cur][r0_smem][koff + t];
            unsigned int a1 = smem.main.a_codes[cur][r1_smem][koff + t];
            unsigned int a2 = smem.main.a_codes[cur][r0_smem][koff + 4u + t];
            unsigned int a3 = smem.main.a_codes[cur][r1_smem][koff + 4u + t];
            unsigned int sa = (t == 0u) ? smem.main.a_scales[cur][r0_smem][sub]
                            : ((t == 1u) ? smem.main.a_scales[cur][r1_smem][sub] : 0u);
            #pragma unroll
            for (unsigned int nt = 0u; nt < 8u; ++nt) {
                if (nt < n_tiles) {
                    unsigned int bn = nt * 8u + g;
                    unsigned int b0 = smem.main.b_codes[0][bn][koff + t];
                    unsigned int b1 = smem.main.b_codes[0][bn][koff + 4u + t];
                    unsigned int sb = (t == 0u) ? smem.main.b_scales[0][bn][sub] : 0u;
                    l3_mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1, sa, sb);

                    b0 = smem.main.b_codes[1][bn][koff + t];
                    b1 = smem.main.b_codes[1][bn][koff + 4u + t];
                    sb = (t == 0u) ? smem.main.b_scales[1][bn][sub] : 0u;
                    l3_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0, b1, sa, sb);

                    b0 = smem.main.b_codes[2][bn][koff + t];
                    b1 = smem.main.b_codes[2][bn][koff + 4u + t];
                    sb = (t == 0u) ? smem.main.b_scales[2][bn][sub] : 0u;
                    l3_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0, b1, sa, sb);
                }
            }
        }
        __syncthreads();
    }

    float ds2 = down_scale2[e];
    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
    #pragma unroll
    for (unsigned int nt = 0u; nt < 8u; ++nt) {
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < count) {
                float wt = s_wts[col0] * ds2;
                float g0 = s_g0[col0], g1 = s_g1[col0];
                smem.epi[col0][r0_smem] = (d_hi[nt][0] * g0 + d_lo[nt][0] * g1) * wt;
                smem.epi[col0][r1_smem] = (d_hi[nt][2] * g0 + d_lo[nt][2] * g1) * wt;
            }
            if (col1 < count) {
                float wt = s_wts[col1] * ds2;
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.epi[col1][r0_smem] = (d_hi[nt][1] * g0 + d_lo[nt][1] * g1) * wt;
                smem.epi[col1][r1_smem] = (d_hi[nt][3] * g0 + d_lo[nt][3] * g1) * wt;
            }
        }
    }
    __syncthreads();

    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    for (unsigned int n = tid >> 4; n < count; n += 8u) {
        float* dst = mlp_out + (size_t)s_toks[n] * rows + row_base;
        float4 v = *reinterpret_cast<const float4*>(&smem.epi[n][r_vec]);
        atomicAdd(&dst[0], v.x);
        atomicAdd(&dst[1], v.y);
        atomicAdd(&dst[2], v.z);
        atomicAdd(&dst[3], v.w);
    }
}

// ============================================================================
// 14. Phase 6B High-Throughput Prefill FP8 TC GEMM (`128x64 K=128`, 2-stage cp.async)
// ============================================================================

// 2-stage `cp.async.cg` XOR-swizzled `128x64 K=128` Blackwell (`sm_121a`) `m16n8k32` FP8 E4M3
// Tensor Core GEMM for `128x128` block-scaled weights (`49,664 B` dynamic shared memory).
// 8 warps (256 threads, 4x2 warp grid) own 128 output rows (one exact 128-row scale block) x
// 64 tokens per CTA, overlapping global loads of `bg + 1` with Tensor Core compute of `bg`
// with zero shared-memory bank conflicts (`~105 TFLOP/s` on GB10).
// Requires `rows % 128 == 0`, `cols % 128 == 0`, `block_rows == 128`, `block_cols == 128`.
// Grid: (rows / 128, (batch + 63) / 64, 1), Block: (256, 1, 1), DynSmem: 49,664 bytes.
template <bool OUT_BF16>
static __device__ __forceinline__ void l3_fp8_b128_tc_gemm_128x64_impl(
    const unsigned char* __restrict__ w,
    const float* __restrict__ w_scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    void* __restrict__ out_raw,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch
) {
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem_w = smem_raw;                                  // [2][128][128] = 32,768 B
    unsigned char* smem_x = smem_raw + 32768u;                         // [2][64][128]  = 16,384 B
    float* smem_xs = reinterpret_cast<float*>(smem_raw + 49152u);      // [2][64]       =    512 B

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int wm = warp >> 1;      // 0..3 -> 32 rows/warp (two m16 tiles)
    unsigned int wn = warp & 1u;      // 0..1 -> 32 tokens/warp (four n8 tiles)
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;       // 0..7
    unsigned int k_q = (lane & 3u) << 2;

    unsigned int row_base = blockIdx.x * 128u;
    unsigned int tok_base = blockIdx.y * 64u;
    if (row_base >= rows) return;

    unsigned int n_groups = cols >> 7;
    const float* ws_row = w_scales + (size_t)blockIdx.x * n_groups;

    unsigned int c8 = tid & 7u;       // 0..7 (16-byte chunk in K=128)
    unsigned int r_lo = tid >> 3;     // 0..31

    auto load_stage = [&](unsigned int st, unsigned int bg) {
        unsigned int k_off = bg << 7;
        unsigned char* w_st = smem_w + (size_t)st * 16384u;
        unsigned char* x_st = smem_x + (size_t)st * 8192u;
        float* xs_st = smem_xs + (size_t)st * 64u;

        #pragma unroll
        for (unsigned int rep = 0u; rep < 4u; ++rep) {
            unsigned int r = r_lo + rep * 32u;
            unsigned int swiz_c = c8 ^ (r & 7u);
            l3_cp_async_16(
                w_st + (size_t)r * 128u + (swiz_c << 4),
                w + (size_t)(row_base + r) * cols + k_off + (c8 << 4),
                true
            );
        }
        #pragma unroll
        for (unsigned int rep = 0u; rep < 2u; ++rep) {
            unsigned int tx = r_lo + rep * 32u;
            unsigned int tx_abs = tok_base + tx;
            unsigned int swiz_c = c8 ^ (tx & 7u);
            bool live = tx_abs < batch;
            const unsigned char* src = live ? (x_e4m3 + (size_t)tx_abs * cols + k_off + (c8 << 4)) : x_e4m3;
            l3_cp_async_16(x_st + (size_t)tx * 128u + (swiz_c << 4), src, live);
        }
        if (tid < 64u) {
            unsigned int tx_abs = tok_base + tid;
            xs_st[tid] = (tx_abs < batch) ? __ldg(&x_scales[(size_t)tx_abs * n_groups + bg]) : 0.0f;
        }
        l3_cp_async_commit();
    };

    float acc0[2][4], acc1[2][4], acc2[2][4], acc3[2][4];
    #pragma unroll
    for (unsigned int m = 0u; m < 2u; ++m) {
        #pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
            acc0[m][nt] = 0.0f; acc1[m][nt] = 0.0f; acc2[m][nt] = 0.0f; acc3[m][nt] = 0.0f;
        }
    }

    if (n_groups > 0u) {
        load_stage(0u, 0u);
    }

    unsigned int r_sm0 = wm * 32u + g;
    unsigned int r_sm1 = r_sm0 + 8u;
    unsigned int r_sm2 = r_sm0 + 16u;
    unsigned int r_sm3 = r_sm0 + 24u;
    unsigned int x_base_n = wn * 32u + g;

    for (unsigned int bg = 0u; bg < n_groups; ++bg) {
        unsigned int cur = bg & 1u;
        if (bg + 1u < n_groups) {
            load_stage(cur ^ 1u, bg + 1u);
            l3_cp_async_wait<1>();
        } else {
            l3_cp_async_wait<0>();
        }
        __syncthreads();

        const unsigned char* w_cur = smem_w + (size_t)cur * 16384u;
        const unsigned char* x_cur = smem_x + (size_t)cur * 8192u;
        const float* xs_cur = smem_xs + (size_t)cur * 64u;
        float ws = __ldg(&ws_row[bg]);

        float p0[2][4], p1[2][4], p2[2][4], p3[2][4];
        #pragma unroll
        for (unsigned int m = 0u; m < 2u; ++m) {
            #pragma unroll
            for (unsigned int nt = 0u; nt < 4u; ++nt) {
                p0[m][nt] = 0.0f; p1[m][nt] = 0.0f; p2[m][nt] = 0.0f; p3[m][nt] = 0.0f;
            }
        }

        #pragma unroll
        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            unsigned int off0 = (((sub << 1) ^ g) << 4) + k_q;
            unsigned int off1 = ((((sub << 1) | 1u) ^ g) << 4) + k_q;

            unsigned int a0_0 = *reinterpret_cast<const unsigned int*>(w_cur + (size_t)r_sm0 * 128u + off0);
            unsigned int a1_0 = *reinterpret_cast<const unsigned int*>(w_cur + (size_t)r_sm1 * 128u + off0);
            unsigned int a2_0 = *reinterpret_cast<const unsigned int*>(w_cur + (size_t)r_sm0 * 128u + off1);
            unsigned int a3_0 = *reinterpret_cast<const unsigned int*>(w_cur + (size_t)r_sm1 * 128u + off1);

            unsigned int a0_1 = *reinterpret_cast<const unsigned int*>(w_cur + (size_t)r_sm2 * 128u + off0);
            unsigned int a1_1 = *reinterpret_cast<const unsigned int*>(w_cur + (size_t)r_sm3 * 128u + off0);
            unsigned int a2_1 = *reinterpret_cast<const unsigned int*>(w_cur + (size_t)r_sm2 * 128u + off1);
            unsigned int a3_1 = *reinterpret_cast<const unsigned int*>(w_cur + (size_t)r_sm3 * 128u + off1);

            #pragma unroll
            for (unsigned int nt = 0u; nt < 4u; ++nt) {
                unsigned int nx = x_base_n + nt * 8u;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(x_cur + (size_t)nx * 128u + off0);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(x_cur + (size_t)nx * 128u + off1);
                l3_mma_m16n8k32_e4m3(
                    p0[0][nt], p1[0][nt], p2[0][nt], p3[0][nt],
                    a0_0, a1_0, a2_0, a3_0, b0, b1,
                    p0[0][nt], p1[0][nt], p2[0][nt], p3[0][nt]
                );
                l3_mma_m16n8k32_e4m3(
                    p0[1][nt], p1[1][nt], p2[1][nt], p3[1][nt],
                    a0_1, a1_1, a2_1, a3_1, b0, b1,
                    p0[1][nt], p1[1][nt], p2[1][nt], p3[1][nt]
                );
            }
        }

        #pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
            unsigned int te = wn * 32u + nt * 8u + ((lane & 3u) << 1);
            float se = ws * xs_cur[te];
            float so = ws * xs_cur[te + 1u];
            #pragma unroll
            for (unsigned int m = 0u; m < 2u; ++m) {
                acc0[m][nt] = fmaf(p0[m][nt], se, acc0[m][nt]);
                acc1[m][nt] = fmaf(p1[m][nt], so, acc1[m][nt]);
                acc2[m][nt] = fmaf(p2[m][nt], se, acc2[m][nt]);
                acc3[m][nt] = fmaf(p3[m][nt], so, acc3[m][nt]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int m = 0u; m < 2u; ++m) {
        unsigned int r_abs0 = row_base + wm * 32u + m * 16u + g;
        unsigned int r_abs1 = r_abs0 + 8u;
        #pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
            unsigned int te = tok_base + wn * 32u + nt * 8u + ((lane & 3u) << 1);
            unsigned int to = te + 1u;
            if (OUT_BF16) {
                unsigned short* out_b = reinterpret_cast<unsigned short*>(out_raw);
                if (te < batch) {
                    out_b[(size_t)te * rows + r_abs0] = l3_f32_to_bf16_rne(acc0[m][nt]);
                    out_b[(size_t)te * rows + r_abs1] = l3_f32_to_bf16_rne(acc2[m][nt]);
                }
                if (to < batch) {
                    out_b[(size_t)to * rows + r_abs0] = l3_f32_to_bf16_rne(acc1[m][nt]);
                    out_b[(size_t)to * rows + r_abs1] = l3_f32_to_bf16_rne(acc3[m][nt]);
                }
            } else {
                float* out = reinterpret_cast<float*>(out_raw);
                if (te < batch) {
                    out[(size_t)te * rows + r_abs0] = acc0[m][nt];
                    out[(size_t)te * rows + r_abs1] = acc2[m][nt];
                }
                if (to < batch) {
                    out[(size_t)to * rows + r_abs0] = acc1[m][nt];
                    out[(size_t)to * rows + r_abs1] = acc3[m][nt];
                }
            }
        }
    }
}

extern "C" __global__ void l3_fp8_b128_tc_gemm_128x64(
    const unsigned char* __restrict__ w,
    const float* __restrict__ w_scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch
) {
    l3_fp8_b128_tc_gemm_128x64_impl<false>(w, w_scales, x_e4m3, x_scales, out, rows, cols, batch);
}

// Direct BF16-epilogue variant of `l3_fp8_b128_tc_gemm_128x64` writing directly into the
// mapped BF16 AllReduce buffer for attention output projections (`o_proj` / `dense`).
extern "C" __global__ void l3_fp8_b128_tc_gemm_128x64_bf16(
    const unsigned char* __restrict__ w,
    const float* __restrict__ w_scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    unsigned short* __restrict__ out_bf16,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch
) {
    l3_fp8_b128_tc_gemm_128x64_impl<true>(w, w_scales, x_e4m3, x_scales, out_bf16, rows, cols, batch);
}

static __device__ __forceinline__ unsigned int l3_pack_bf16x2(float lo, float hi) {
    unsigned int r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

static __device__ __forceinline__ void l3_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// 64x64 Blackwell (`sm_121a`) `m16n8k16` BF16 Tensor Core GEMM with on-the-fly F32->BF16 RNE
// activation conversion in shared memory (zero extra activation buffer). Accelerates MoE routers,
// CSA indexer `wq_b`/`wk`/`wk_gate`, and DSpark `target_proj`/`kv_a_proj` during prefill by >20x.
// Requires `rows % 64 == 0`, `cols % 32 == 0`.
// Grid: (rows / 64, (batch + 63) / 64, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_bf16_tc_gemm_64x64(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch
) {
    constexpr unsigned int NTILES = 8u;
    __shared__ __align__(16) unsigned short smem_w[64][40];
    __shared__ __align__(16) unsigned short smem_x[64][40];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_p = (lane & 3u) << 1;

    unsigned int row_base = blockIdx.x * 64u;
    unsigned int tok_base = blockIdx.y * 64u;
    if (row_base >= rows) return;

    unsigned int r_lo = tid >> 2; // 0..31
    unsigned int c4 = tid & 3u;   // 0..3 (8 BF16s = 16 B)
    unsigned int r0_sm = warp * 16u + g;
    unsigned int r1_sm = r0_sm + 8u;

    float acc0[NTILES], acc1[NTILES], acc2[NTILES], acc3[NTILES];
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        acc0[nt] = 0.0f; acc1[nt] = 0.0f; acc2[nt] = 0.0f; acc3[nt] = 0.0f;
    }

    for (unsigned int k0 = 0u; k0 < cols; k0 += 32u) {
        #pragma unroll
        for (unsigned int rep = 0u; rep < 2u; ++rep) {
            unsigned int r = r_lo + rep * 32u;
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + (size_t)(row_base + r) * cols + k0 + c4 * 8u));
            *reinterpret_cast<uint4*>(&smem_w[r][c4 * 8u]) = wv;

            unsigned int tx_abs = tok_base + r;
            uint4 xb = make_uint4(0u, 0u, 0u, 0u);
            if (tx_abs < batch) {
                const float4* xf = reinterpret_cast<const float4*>(x + (size_t)tx_abs * cols + k0 + c4 * 8u);
                float4 v0 = __ldg(&xf[0]);
                float4 v1 = __ldg(&xf[1]);
                xb.x = l3_pack_bf16x2(v0.x, v0.y);
                xb.y = l3_pack_bf16x2(v0.z, v0.w);
                xb.z = l3_pack_bf16x2(v1.x, v1.y);
                xb.w = l3_pack_bf16x2(v1.z, v1.w);
            }
            *reinterpret_cast<uint4*>(&smem_x[r][c4 * 8u]) = xb;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int sub = 0u; sub < 2u; ++sub) {
            unsigned int ks = sub * 16u + k_p;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][ks]);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][ks]);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][ks + 8u]);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][ks + 8u]);

            #pragma unroll
            for (unsigned int nt = 0u; nt < NTILES; ++nt) {
                unsigned int nx = nt * 8u + g;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_x[nx][ks]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_x[nx][ks + 8u]);
                l3_mma_m16n8k16_bf16(acc0[nt], acc1[nt], acc2[nt], acc3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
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

// ============================================================================
// 15. Phase 7A Tensor Core CSA Prefill (`kvlora=512, nope=128, rope=64, vd=128`)
// ============================================================================

// Tensor Core `m16n8k16` BF16 Q-absorption + interleaved RoPE for CSA prefill (`batch >= 16`).
// Computes `q_abs_rot[t, h, 0..512] = q_b[t, h, 0..128] @ w_kc[h, 0..128, 0..512]` and applies
// interleaved 1D/3D mRoPE to `q_b[t, h, 128..192]` -> `q_abs_rot[t, h, 512..576]`.
// Grid: (local_nh, 8, (batch + 63) / 64), Block: (128, 1, 1)
extern "C" __global__ void l3_csa_q_absorb_rope_tc_d512(
    const float* __restrict__ q_b,
    const unsigned short* __restrict__ w_kc_bf16,
    float* __restrict__ q_abs_rot,
    unsigned int rope_pos_base,
    const unsigned int* __restrict__ rope_pos_3d,
    unsigned int mrope_hw_len,
    unsigned int local_nh,
    unsigned int batch,
    float rope_theta
) {
    constexpr unsigned int NOPE = 128u;
    constexpr unsigned int ROPE = 64u;
    constexpr unsigned int QK_HD = 192u;
    constexpr unsigned int KVL = 512u;
    constexpr unsigned int Q_STRIDE = 576u;
    constexpr unsigned int NTILES = 8u;

    // `smem_w` uses 34-short row stride (68 B = 17 banks, coprime to 32) for conflict-free MMA reads.
    __shared__ __align__(16) unsigned short smem_w[64][34];
    __shared__ __align__(16) unsigned short smem_x[64][40];

    unsigned int h = blockIdx.x;
    unsigned int r_base = blockIdx.y * 64u;
    unsigned int tok_base = blockIdx.z * 64u;
    if (h >= local_nh || tok_base >= batch) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_p = (lane & 3u) << 1;

    unsigned int r0_sm = warp * 16u + g;
    unsigned int r1_sm = r0_sm + 8u;
    unsigned int dl_lo = tid >> 3;  // 0..15
    unsigned int rg = tid & 7u;     // 0..7 (8 BF16s along r)
    unsigned int t_lo = tid >> 2;   // 0..31
    unsigned int d4 = tid & 3u;     // 0..3 (8 floats along d)

    const unsigned short* wkc_h = w_kc_bf16 + (size_t)h * NOPE * KVL;

    float acc0[NTILES], acc1[NTILES], acc2[NTILES], acc3[NTILES];
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        acc0[nt] = 0.0f; acc1[nt] = 0.0f; acc2[nt] = 0.0f; acc3[nt] = 0.0f;
    }

    for (unsigned int d0 = 0u; d0 < NOPE; d0 += 32u) {
        // Coalesced load of `w_kc[h, d0..d0+32, r_base..r_base+64]`, transposed into `smem_w[r][d]`.
        #pragma unroll
        for (unsigned int rep = 0u; rep < 2u; ++rep) {
            unsigned int d_loc = dl_lo + rep * 16u;
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(
                wkc_h + (size_t)(d0 + d_loc) * KVL + r_base + rg * 8u
            ));
            unsigned int r_off = rg * 8u;
            smem_w[r_off + 0u][d_loc] = (unsigned short)(wv.x & 0xffffu);
            smem_w[r_off + 1u][d_loc] = (unsigned short)(wv.x >> 16);
            smem_w[r_off + 2u][d_loc] = (unsigned short)(wv.y & 0xffffu);
            smem_w[r_off + 3u][d_loc] = (unsigned short)(wv.y >> 16);
            smem_w[r_off + 4u][d_loc] = (unsigned short)(wv.z & 0xffffu);
            smem_w[r_off + 5u][d_loc] = (unsigned short)(wv.z >> 16);
            smem_w[r_off + 6u][d_loc] = (unsigned short)(wv.w & 0xffffu);
            smem_w[r_off + 7u][d_loc] = (unsigned short)(wv.w >> 16);

            unsigned int t_loc = t_lo + rep * 32u;
            unsigned int t_abs = tok_base + t_loc;
            uint4 xb = make_uint4(0u, 0u, 0u, 0u);
            if (t_abs < batch) {
                const float4* xf = reinterpret_cast<const float4*>(
                    q_b + ((size_t)t_abs * local_nh + h) * QK_HD + d0 + d4 * 8u
                );
                float4 v0 = __ldg(&xf[0]);
                float4 v1 = __ldg(&xf[1]);
                xb.x = l3_pack_bf16x2(v0.x, v0.y);
                xb.y = l3_pack_bf16x2(v0.z, v0.w);
                xb.z = l3_pack_bf16x2(v1.x, v1.y);
                xb.w = l3_pack_bf16x2(v1.z, v1.w);
            }
            *reinterpret_cast<uint4*>(&smem_x[t_loc][d4 * 8u]) = xb;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int sub = 0u; sub < 2u; ++sub) {
            unsigned int ks = sub * 16u + k_p;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][ks]);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][ks]);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][ks + 8u]);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][ks + 8u]);

            #pragma unroll
            for (unsigned int nt = 0u; nt < NTILES; ++nt) {
                unsigned int nx = nt * 8u + g;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_x[nx][ks]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_x[nx][ks + 8u]);
                l3_mma_m16n8k16_bf16(acc0[nt], acc1[nt], acc2[nt], acc3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    unsigned int r_abs0 = r_base + r0_sm;
    unsigned int r_abs1 = r_base + r1_sm;
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        unsigned int te = tok_base + nt * 8u + ((lane & 3u) << 1);
        unsigned int to = te + 1u;
        if (te < batch) {
            float* dst = q_abs_rot + ((size_t)te * local_nh + h) * Q_STRIDE;
            dst[r_abs0] = acc0[nt];
            dst[r_abs1] = acc2[nt];
        }
        if (to < batch) {
            float* dst = q_abs_rot + ((size_t)to * local_nh + h) * Q_STRIDE;
            dst[r_abs0] = acc1[nt];
            dst[r_abs1] = acc3[nt];
        }
    }

    if (blockIdx.y == 0u) {
        unsigned int t_cnt = batch - tok_base;
        if (t_cnt > 64u) t_cnt = 64u;
        unsigned int total_pairs = t_cnt * (ROPE >> 1);
        for (unsigned int idx = tid; idx < total_pairs; idx += 128u) {
            unsigned int tl = idx >> 5;
            unsigned int pair = idx & 31u;
            unsigned int t_abs = tok_base + tl;
            const float* qbh = q_b + ((size_t)t_abs * local_nh + h) * QK_HD;
            float e = qbh[NOPE + 2u * pair];
            float o = qbh[NOPE + 2u * pair + 1u];
            unsigned int rp = l3_mrope_coord(rope_pos_3d, t_abs, rope_pos_base + t_abs, pair, mrope_hw_len);
            l3_rope_pair(e, o, rp, pair, ROPE, rope_theta);
            float* dst = q_abs_rot + ((size_t)t_abs * local_nh + h) * Q_STRIDE;
            dst[KVL + 2u * pair] = e;
            dst[KVL + 2u * pair + 1u] = o;
        }
    }
}

// Tensor Core `m16n8k16` BF16 FlashAttention-MLA context kernel (`kvlora=512, rope=64`).
// Processes 32 heads x 32 KV tokens per tile with `584`-short smem stride (0-way bank conflicts
// on both `Q @ K^T` and `P @ V`) and writes gated BF16 context `ctx_bf16[batch, local_nh, 512]`.
// Dynamic shared memory required: `81,664` bytes.
// Grid: ((local_nh + 31) / 32, batch, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_csa_mla_ctx_tc_d512(
    const float* __restrict__ q_abs_rot,
    const unsigned char* __restrict__ kv_cache,
    const float* __restrict__ g_head,
    const unsigned int* __restrict__ selected_tokens,
    const unsigned int* __restrict__ selected_counts,
    unsigned short* __restrict__ ctx_bf16,
    unsigned int pos,
    unsigned int local_nh,
    unsigned int max_selected,
    unsigned int use_sparse,
    float scale,
    unsigned int kv_mode
) {
    constexpr unsigned int KVL = 512u;
    constexpr unsigned int ROPE = 64u;
    constexpr unsigned int KV_STRIDE = 576u;
    constexpr unsigned int KV_G8 = 72u;     // 576 / 8
    constexpr unsigned int SM_STRIDE = 584u; // 1168 B (16B aligned, 292 banks = 4 mod 32 -> 0 conflicts)
    constexpr unsigned int S_STRIDE = 36u;

    extern __shared__ unsigned char smem_raw[];
    unsigned short* smem_q = reinterpret_cast<unsigned short*>(smem_raw);                 // [32][584] = 37,376 B
    unsigned short* smem_kv = reinterpret_cast<unsigned short*>(smem_raw + 37376u);       // [32][584] = 37,376 B
    float* smem_s = reinterpret_cast<float*>(smem_raw + 74752u);                          // [32][36]  =  4,608 B
    unsigned short* smem_p = reinterpret_cast<unsigned short*>(smem_raw + 79360u);        // [32][36]  =  2,304 B

    __shared__ float smem_m[32];
    __shared__ float smem_l[32];
    __shared__ float smem_alpha[32];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_p = (lane & 3u) << 1;

    unsigned int h_base = blockIdx.x * 32u;
    unsigned int b = blockIdx.y;
    if (h_base >= local_nh) return;

    unsigned int warp_h = warp >> 2; // 0..1 (16 heads each)
    unsigned int warp_d = warp & 3u; // 0..3 (8 KV cols for S, 128 latent dims for O)
    unsigned int h0_loc = warp_h * 16u + g;
    unsigned int h1_loc = h0_loc + 8u;

    if (tid < 32u) {
        smem_m[tid] = -3.402823466e+38f;
        smem_l[tid] = 0.0f;
        smem_alpha[tid] = 0.0f;
    }

    // Load `[32 heads, 576]` Q tile into `smem_q` as BF16.
    for (unsigned int idx = tid; idx < 32u * KV_G8; idx += 256u) {
        unsigned int hh = idx / KV_G8;
        unsigned int g8 = idx - hh * KV_G8;
        unsigned int h_abs = h_base + hh;
        uint4 qb = make_uint4(0u, 0u, 0u, 0u);
        if (h_abs < local_nh) {
            const float4* qf = reinterpret_cast<const float4*>(
                q_abs_rot + ((size_t)b * local_nh + h_abs) * KV_STRIDE + g8 * 8u
            );
            float4 v0 = __ldg(&qf[0]);
            float4 v1 = __ldg(&qf[1]);
            qb.x = l3_pack_bf16x2(v0.x, v0.y);
            qb.y = l3_pack_bf16x2(v0.z, v0.w);
            qb.z = l3_pack_bf16x2(v1.x, v1.y);
            qb.w = l3_pack_bf16x2(v1.z, v1.w);
        }
        *reinterpret_cast<uint4*>(smem_q + hh * SM_STRIDE + g8 * 8u) = qb;
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (unsigned int nt = 0u; nt < 16u; ++nt) {
        o0[nt] = 0.0f; o1[nt] = 0.0f; o2[nt] = 0.0f; o3[nt] = 0.0f;
    }

    unsigned int n_sel = use_sparse ? selected_counts[b] : (pos + b + 1u);
    const unsigned int* sel = selected_tokens + (size_t)b * max_selected;
    size_t kv_rb = l3_kv_row_bytes(KVL, ROPE, kv_mode);

    for (unsigned int k0 = 0u; k0 < n_sel; k0 += 32u) {
        unsigned int k_cnt = (k0 + 32u <= n_sel) ? 32u : (n_sel - k0);

        // 1. Load up to 32 KV vectors into `smem_kv[32][584]` as BF16.
        for (unsigned int idx = tid; idx < 32u * KV_G8; idx += 256u) {
            unsigned int kk = idx / KV_G8;
            unsigned int g8 = idx - kk * KV_G8;
            uint4 kvb = make_uint4(0u, 0u, 0u, 0u);
            if (kk < k_cnt) {
                unsigned int tok_idx = use_sparse ? sel[k0 + kk] : (k0 + kk);
                const unsigned char* row = kv_cache + (size_t)tok_idx * kv_rb;
                if (kv_mode == 0u) {
                    const float4* src = reinterpret_cast<const float4*>(row) + g8 * 2u;
                    float4 v0 = __ldg(&src[0]);
                    float4 v1 = __ldg(&src[1]);
                    kvb.x = l3_pack_bf16x2(v0.x, v0.y);
                    kvb.y = l3_pack_bf16x2(v0.z, v0.w);
                    kvb.z = l3_pack_bf16x2(v1.x, v1.y);
                    kvb.w = l3_pack_bf16x2(v1.z, v1.w);
                } else if (kv_mode == 1u) {
                    kvb = __ldg(reinterpret_cast<const uint4*>(row) + g8);
                } else {
                    if (g8 < 64u) {
                        float sc = __ldg(reinterpret_cast<const float*>(row + KVL + ROPE * 2u));
                        uint2 wb = __ldg(reinterpret_cast<const uint2*>(row) + g8);
                        float2 p0, p1, p2, p3;
                        l3_decode_e4m3x4(wb.x, p0, p1);
                        l3_decode_e4m3x4(wb.y, p2, p3);
                        kvb.x = l3_pack_bf16x2(p0.x * sc, p0.y * sc);
                        kvb.y = l3_pack_bf16x2(p1.x * sc, p1.y * sc);
                        kvb.z = l3_pack_bf16x2(p2.x * sc, p2.y * sc);
                        kvb.w = l3_pack_bf16x2(p3.x * sc, p3.y * sc);
                    } else {
                        kvb = __ldg(reinterpret_cast<const uint4*>(row + KVL) + (g8 - 64u));
                    }
                }
            }
            *reinterpret_cast<uint4*>(smem_kv + kk * SM_STRIDE + g8 * 8u) = kvb;
        }
        __syncthreads();

        // 2. Score matrix `S[32, 32] = Q[32, 576] @ K[32, 576]^T`: each warp owns `[16 heads, 8 kv]`.
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        unsigned int kv_row = warp_d * 8u + g;
        #pragma unroll 4
        for (unsigned int d0 = 0u; d0 < KV_STRIDE; d0 += 16u) {
            unsigned int ks = d0 + k_p;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(smem_q + h0_loc * SM_STRIDE + ks);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(smem_q + h1_loc * SM_STRIDE + ks);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(smem_q + h0_loc * SM_STRIDE + ks + 8u);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(smem_q + h1_loc * SM_STRIDE + ks + 8u);
            unsigned int b0 = *reinterpret_cast<const unsigned int*>(smem_kv + kv_row * SM_STRIDE + ks);
            unsigned int b1 = *reinterpret_cast<const unsigned int*>(smem_kv + kv_row * SM_STRIDE + ks + 8u);
            l3_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        }
        unsigned int ke = warp_d * 8u + ((lane & 3u) << 1);
        smem_s[h0_loc * S_STRIDE + ke] = s0 * scale;
        smem_s[h0_loc * S_STRIDE + ke + 1u] = s1 * scale;
        smem_s[h1_loc * S_STRIDE + ke] = s2 * scale;
        smem_s[h1_loc * S_STRIDE + ke + 1u] = s3 * scale;
        __syncthreads();

        // 3. Online softmax over all 32 heads (each warp processes 4 heads, 1 lane per KV token).
        #pragma unroll
        for (unsigned int hh = 0u; hh < 4u; ++hh) {
            unsigned int h_loc = warp * 4u + hh;
            float sc = (lane < k_cnt) ? smem_s[h_loc * S_STRIDE + lane] : -3.402823466e+38f;
            float tile_max = l3_warp_max(sc);
            float m_old = smem_m[h_loc];
            float m_new = fmaxf(m_old, tile_max);
            float alpha = (k0 == 0u) ? 0.0f : expf(m_old - m_new);
            float p = (lane < k_cnt) ? expf(sc - m_new) : 0.0f;
            float p_sum = l3_warp_sum(p);
            smem_p[h_loc * S_STRIDE + lane] = l3_f32_to_bf16_rne(p);
            if (lane == 0u) {
                smem_m[h_loc] = m_new;
                smem_l[h_loc] = smem_l[h_loc] * alpha + p_sum;
                smem_alpha[h_loc] = alpha;
            }
        }
        __syncthreads();

        // 4. Rescale running `O` accumulators and accumulate `P[32, 32] @ V[32, 512]`.
        float alpha0 = smem_alpha[h0_loc];
        float alpha1 = smem_alpha[h1_loc];
        #pragma unroll
        for (unsigned int nt = 0u; nt < 16u; ++nt) {
            o0[nt] *= alpha0;
            o1[nt] *= alpha0;
            o2[nt] *= alpha1;
            o3[nt] *= alpha1;
        }

        unsigned int d_warp = warp_d * 128u;
        #pragma unroll
        for (unsigned int k_sub = 0u; k_sub < 32u; k_sub += 16u) {
            unsigned int ks = k_sub + k_p;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(smem_p + h0_loc * S_STRIDE + ks);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(smem_p + h1_loc * S_STRIDE + ks);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(smem_p + h0_loc * S_STRIDE + ks + 8u);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(smem_p + h1_loc * S_STRIDE + ks + 8u);

            const unsigned short* v_r0 = smem_kv + ks * SM_STRIDE + d_warp + g;
            const unsigned short* v_r1 = smem_kv + (ks + 1u) * SM_STRIDE + d_warp + g;
            const unsigned short* v_r8 = smem_kv + (ks + 8u) * SM_STRIDE + d_warp + g;
            const unsigned short* v_r9 = smem_kv + (ks + 9u) * SM_STRIDE + d_warp + g;

            #pragma unroll
            for (unsigned int nt = 0u; nt < 16u; ++nt) {
                unsigned int off = nt * 8u;
                unsigned int b0 = ((unsigned int)v_r0[off]) | (((unsigned int)v_r1[off]) << 16);
                unsigned int b1 = ((unsigned int)v_r8[off]) | (((unsigned int)v_r9[off]) << 16);
                l3_mma_m16n8k16_bf16(o0[nt], o1[nt], o2[nt], o3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // 5. Apply `sigmoid(g_head) / l_sum` and write BF16 `ctx_bf16[b, h, 512]`.
    unsigned int h0_abs = h_base + h0_loc;
    unsigned int h1_abs = h_base + h1_loc;
    float fac0 = (h0_abs < local_nh && smem_l[h0_loc] > 0.0f)
        ? (l3_sigmoid(g_head[(size_t)b * local_nh + h0_abs]) / smem_l[h0_loc]) : 0.0f;
    float fac1 = (h1_abs < local_nh && smem_l[h1_loc] > 0.0f)
        ? (l3_sigmoid(g_head[(size_t)b * local_nh + h1_abs]) / smem_l[h1_loc]) : 0.0f;

    unsigned int d_warp = warp_d * 128u;
    #pragma unroll
    for (unsigned int nt = 0u; nt < 16u; ++nt) {
        unsigned int d_e = d_warp + nt * 8u + ((lane & 3u) << 1);
        if (h0_abs < local_nh) {
            *reinterpret_cast<unsigned int*>(ctx_bf16 + ((size_t)b * local_nh + h0_abs) * KVL + d_e) =
                l3_pack_bf16x2(o0[nt] * fac0, o1[nt] * fac0);
        }
        if (h1_abs < local_nh) {
            *reinterpret_cast<unsigned int*>(ctx_bf16 + ((size_t)b * local_nh + h1_abs) * KVL + d_e) =
                l3_pack_bf16x2(o2[nt] * fac1, o3[nt] * fac1);
        }
    }
}

// Tensor Core `m16n8k16` BF16 W_vc output absorption for CSA prefill (`kvlora=512, vd=128`).
// Computes `out[t, h, 0..128] = ctx_bf16[t, h, 0..512] @ w_vc[h, 0..512, 0..128]` into F32.
// Grid: (local_nh, 2, (batch + 63) / 64), Block: (128, 1, 1)
extern "C" __global__ void l3_csa_wvc_absorb_tc_d512(
    const unsigned short* __restrict__ ctx_bf16,
    const unsigned short* __restrict__ w_vc_bf16,
    float* __restrict__ out,
    unsigned int local_nh,
    unsigned int batch
) {
    constexpr unsigned int KVL = 512u;
    constexpr unsigned int VD = 128u;
    constexpr unsigned int NTILES = 8u;

    __shared__ __align__(16) unsigned short smem_w[64][34];
    __shared__ __align__(16) unsigned short smem_x[64][40];

    unsigned int h = blockIdx.x;
    unsigned int v_base = blockIdx.y * 64u;
    unsigned int tok_base = blockIdx.z * 64u;
    if (h >= local_nh || tok_base >= batch) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_p = (lane & 3u) << 1;

    unsigned int r0_sm = warp * 16u + g;
    unsigned int r1_sm = r0_sm + 8u;
    unsigned int rl_lo = tid >> 3; // 0..15
    unsigned int vg = tid & 7u;    // 0..7 (8 BF16s along v)
    unsigned int t_lo = tid >> 2;  // 0..31
    unsigned int r4 = tid & 3u;    // 0..3 (8 BF16s along r)

    const unsigned short* wvc_h = w_vc_bf16 + (size_t)h * KVL * VD;

    float acc0[NTILES], acc1[NTILES], acc2[NTILES], acc3[NTILES];
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        acc0[nt] = 0.0f; acc1[nt] = 0.0f; acc2[nt] = 0.0f; acc3[nt] = 0.0f;
    }

    for (unsigned int r0 = 0u; r0 < KVL; r0 += 32u) {
        #pragma unroll
        for (unsigned int rep = 0u; rep < 2u; ++rep) {
            unsigned int r_loc = rl_lo + rep * 16u;
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(
                wvc_h + (size_t)(r0 + r_loc) * VD + v_base + vg * 8u
            ));
            unsigned int v_off = vg * 8u;
            smem_w[v_off + 0u][r_loc] = (unsigned short)(wv.x & 0xffffu);
            smem_w[v_off + 1u][r_loc] = (unsigned short)(wv.x >> 16);
            smem_w[v_off + 2u][r_loc] = (unsigned short)(wv.y & 0xffffu);
            smem_w[v_off + 3u][r_loc] = (unsigned short)(wv.y >> 16);
            smem_w[v_off + 4u][r_loc] = (unsigned short)(wv.z & 0xffffu);
            smem_w[v_off + 5u][r_loc] = (unsigned short)(wv.z >> 16);
            smem_w[v_off + 6u][r_loc] = (unsigned short)(wv.w & 0xffffu);
            smem_w[v_off + 7u][r_loc] = (unsigned short)(wv.w >> 16);

            unsigned int t_loc = t_lo + rep * 32u;
            unsigned int t_abs = tok_base + t_loc;
            uint4 xb = (t_abs < batch)
                ? __ldg(reinterpret_cast<const uint4*>(
                    ctx_bf16 + ((size_t)t_abs * local_nh + h) * KVL + r0 + r4 * 8u
                  ))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem_x[t_loc][r4 * 8u]) = xb;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int sub = 0u; sub < 2u; ++sub) {
            unsigned int ks = sub * 16u + k_p;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][ks]);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][ks]);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][ks + 8u]);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][ks + 8u]);

            #pragma unroll
            for (unsigned int nt = 0u; nt < NTILES; ++nt) {
                unsigned int nx = nt * 8u + g;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_x[nx][ks]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_x[nx][ks + 8u]);
                l3_mma_m16n8k16_bf16(acc0[nt], acc1[nt], acc2[nt], acc3[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    unsigned int v_abs0 = v_base + r0_sm;
    unsigned int v_abs1 = v_base + r1_sm;
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        unsigned int te = tok_base + nt * 8u + ((lane & 3u) << 1);
        unsigned int to = te + 1u;
        if (te < batch) {
            float* dst = out + ((size_t)te * local_nh + h) * VD;
            dst[v_abs0] = acc0[nt];
            dst[v_abs1] = acc2[nt];
        }
        if (to < batch) {
            float* dst = out + ((size_t)to * local_nh + h) * VD;
            dst[v_abs0] = acc1[nt];
            dst[v_abs1] = acc3[nt];
        }
    }
}

// ============================================================================
// 16. Phase 7B Tensor Core CSA Indexer Scoring & BF16 Embed Unpack
// ============================================================================

// Unpacks BF16 `src[n]` into F32 `dst[n]` (exact round-trip for vocab-sharded BF16 embeddings).
// Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_bf16_to_f32_buf(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) dst[i] = l3_bf16_to_f32(src[i]);
}

// Blackwell `m16n8k16` BF16 Tensor Core CSA indexer block scoring (`index_n_heads=32, index_head_dim=128`).
// Scores up to 256 pooled key blocks (4 tiles of 64) per CTA against one query token's 32 heads,
// keeping `Q_idx[32][128]` and `iw[32]` resident in shared memory across all 4 tiles (~30x faster
// than scalar at 8K-512K context across F32, BF16, and FP8 pooled keys).
// Grid: ((active_blocks + 255) / 256, qb, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_csa_indexer_score_blocks_tc(
    const float* __restrict__ iq,
    const float* __restrict__ iw,
    const unsigned char* __restrict__ pooled_keys,
    float* __restrict__ block_scores,
    unsigned int pos,
    unsigned int ratio,
    unsigned int max_blocks,
    unsigned int active_blocks,
    unsigned int kv_mode
) {
    constexpr unsigned int INH = 32u;
    constexpr unsigned int IDIM = 128u;
    constexpr unsigned int G8_PER_ROW = 16u; // 128 / 8
    constexpr unsigned int SM_STRIDE = 136u; // 272 B (16B aligned, 68 banks = 4 mod 32 -> 0 conflicts)

    __shared__ __align__(16) unsigned short smem_q[INH][SM_STRIDE];
    __shared__ __align__(16) unsigned short smem_k[64][SM_STRIDE];
    __shared__ float smem_iw[INH];
    __shared__ float smem_out[2][64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int wh = warp >> 1; // 0..1 (16 heads each)
    unsigned int wb = warp & 1u; // 0..1 (32 blocks each = 4 N-tiles)
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_p = (lane & 3u) << 1;

    unsigned int t = blockIdx.y;
    unsigned int blk_group_base = blockIdx.x * 256u;
    if (blk_group_base >= active_blocks) return;

    unsigned int complete = (pos + t + 1u) / ratio;

    // Load `iq[t, 32, 128]` into `smem_q` as BF16 and `iw[t, 32]` into `smem_iw` once per CTA.
    for (unsigned int idx = tid; idx < INH * G8_PER_ROW; idx += 128u) {
        unsigned int hh = idx >> 4;
        unsigned int g8 = idx & 15u;
        const float4* qf = reinterpret_cast<const float4*>(iq + ((size_t)t * INH + hh) * IDIM + g8 * 8u);
        float4 v0 = __ldg(&qf[0]);
        float4 v1 = __ldg(&qf[1]);
        uint4 qb = make_uint4(
            l3_pack_bf16x2(v0.x, v0.y),
            l3_pack_bf16x2(v0.z, v0.w),
            l3_pack_bf16x2(v1.x, v1.y),
            l3_pack_bf16x2(v1.z, v1.w)
        );
        *reinterpret_cast<uint4*>(&smem_q[hh][g8 * 8u]) = qb;
    }
    if (tid < INH) {
        smem_iw[tid] = __ldg(&iw[(size_t)t * INH + tid]);
    }
    __syncthreads();

    size_t pk_rb = l3_pk_row_bytes(IDIM, kv_mode);
    unsigned int h0 = wh * 16u + g;
    unsigned int h1 = h0 + 8u;
    float w0 = smem_iw[h0];
    float w1 = smem_iw[h1];
    unsigned int lane_col = (lane & 3u) << 1;

    for (unsigned int tile = 0u; tile < 4u; ++tile) {
        unsigned int b0 = blk_group_base + tile * 64u;
        if (b0 >= active_blocks) break;
        if (b0 >= complete) {
            if (tid < 64u) {
                unsigned int blk = b0 + tid;
                if (blk < active_blocks && blk < max_blocks) {
                    block_scores[(size_t)t * max_blocks + blk] = -3.402823466e+38f;
                }
            }
            continue;
        }

        // Load up to 64 pooled key blocks into `smem_k[64][136]` as BF16.
        for (unsigned int idx = tid; idx < 64u * G8_PER_ROW; idx += 128u) {
            unsigned int kk = idx >> 4;
            unsigned int g8 = idx & 15u;
            unsigned int blk = b0 + kk;
            uint4 kb = make_uint4(0u, 0u, 0u, 0u);
            if (blk < complete && blk < active_blocks) {
                const unsigned char* row = pooled_keys + (size_t)blk * pk_rb;
                if (kv_mode == 0u) {
                    const float4* src = reinterpret_cast<const float4*>(row) + g8 * 2u;
                    float4 v0 = __ldg(&src[0]);
                    float4 v1 = __ldg(&src[1]);
                    kb.x = l3_pack_bf16x2(v0.x, v0.y);
                    kb.y = l3_pack_bf16x2(v0.z, v0.w);
                    kb.z = l3_pack_bf16x2(v1.x, v1.y);
                    kb.w = l3_pack_bf16x2(v1.z, v1.w);
                } else if (kv_mode == 1u) {
                    kb = __ldg(reinterpret_cast<const uint4*>(row) + g8);
                } else {
                    float sc = __ldg(reinterpret_cast<const float*>(row + IDIM));
                    uint2 wb8 = __ldg(reinterpret_cast<const uint2*>(row) + g8);
                    float2 p0, p1, p2, p3;
                    l3_decode_e4m3x4(wb8.x, p0, p1);
                    l3_decode_e4m3x4(wb8.y, p2, p3);
                    kb.x = l3_pack_bf16x2(p0.x * sc, p0.y * sc);
                    kb.y = l3_pack_bf16x2(p1.x * sc, p1.y * sc);
                    kb.z = l3_pack_bf16x2(p2.x * sc, p2.y * sc);
                    kb.w = l3_pack_bf16x2(p3.x * sc, p3.y * sc);
                }
            }
            *reinterpret_cast<uint4*>(&smem_k[kk][g8 * 8u]) = kb;
        }
        __syncthreads();

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (unsigned int d0 = 0u; d0 < IDIM; d0 += 16u) {
            unsigned int ks = d0 + k_p;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_q[h0][ks]);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_q[h1][ks]);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_q[h0][ks + 8u]);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_q[h1][ks + 8u]);
            #pragma unroll
            for (unsigned int nt = 0u; nt < 4u; ++nt) {
                unsigned int k_row = wb * 32u + nt * 8u + g;
                unsigned int b0_m = *reinterpret_cast<const unsigned int*>(&smem_k[k_row][ks]);
                unsigned int b1_m = *reinterpret_cast<const unsigned int*>(&smem_k[k_row][ks + 8u]);
                l3_mma_m16n8k16_bf16(acc0[nt], acc1[nt], acc2[nt], acc3[nt], a0, a1, a2, a3, b0_m, b1_m);
            }
        }

        // Apply `relu(dot) * iw[h]` and sum across the 8 `g` lanes (16 heads) via warp shuffle.
        #pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
            float se = fmaxf(acc0[nt], 0.0f) * w0 + fmaxf(acc2[nt], 0.0f) * w1;
            float so = fmaxf(acc1[nt], 0.0f) * w0 + fmaxf(acc3[nt], 0.0f) * w1;
            se += __shfl_xor_sync(0xffffffffu, se, 16);
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            so += __shfl_xor_sync(0xffffffffu, so, 16);
            so += __shfl_xor_sync(0xffffffffu, so, 8);
            so += __shfl_xor_sync(0xffffffffu, so, 4);
            if (g == 0u) {
                unsigned int be = wb * 32u + nt * 8u + lane_col;
                smem_out[wh][be] = se;
                smem_out[wh][be + 1u] = so;
            }
        }
        __syncthreads();

        if (tid < 64u) {
            unsigned int blk = b0 + tid;
            if (blk < active_blocks && blk < max_blocks) {
                block_scores[(size_t)t * max_blocks + blk] =
                    (blk < complete) ? (smem_out[0][tid] + smem_out[1][tid]) : -3.402823466e+38f;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 14. Phase 7C Split-K MLA Decode & Fused Prefill Kernels
// ============================================================================

// Split-K stage 1 for CSA MLA (`kvlora=512, rope=64, v_dim=128`), supporting F32/BF16/FP8 KV
// and dense or sparse selection. Saturates all 48 GB10 SMs during decode (`batch <= 16`).
// Grid: ((local_nh + 7) / 8, batch, n_splits), Block: (256, 1, 1)
extern "C" __global__ void l3_csa_mla_attn_gate_d512_splitk_s1(
    const float* __restrict__ q_abs_rot,
    const unsigned char* __restrict__ kv_cache,
    const unsigned int* __restrict__ selected_tokens,
    const unsigned int* __restrict__ selected_counts,
    float* __restrict__ part_ctx,
    float* __restrict__ part_ml,
    unsigned int pos,
    unsigned int local_nh,
    unsigned int max_selected,
    unsigned int use_sparse,
    unsigned int n_splits,
    float scale,
    unsigned int kv_mode
) {
    constexpr unsigned int KVL = 512u;
    constexpr unsigned int ROPE = 64u;
    constexpr unsigned int KV_STRIDE = 576u;
    constexpr unsigned int KV_F4 = 144u;
    size_t kv_rb = l3_kv_row_bytes(KVL, ROPE, kv_mode);

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int hi = blockIdx.x * 8u + warp;
    unsigned int b = blockIdx.y;
    unsigned int sp = blockIdx.z;
    bool valid = (hi < local_nh);

    unsigned int n_sel = use_sparse ? selected_counts[b] : (pos + b + 1u);
    unsigned int chunk = (n_sel + n_splits - 1u) / n_splits;
    unsigned int ks = sp * chunk;
    unsigned int ke = (ks + chunk < n_sel) ? (ks + chunk) : n_sel;
    if (ks >= ke) {
        if (valid && lane == 0u) {
            size_t slot = ((size_t)b * local_nh + hi) * n_splits + sp;
            part_ml[slot * 2u] = -3.402823466e+38f;
            part_ml[slot * 2u + 1u] = 0.0f;
        }
        return;
    }

    const unsigned int* sel = selected_tokens + (size_t)b * max_selected;
    float q_reg[18];
    float ctx_reg[16];
    if (valid) {
        const float* q = q_abs_rot + ((size_t)b * local_nh + hi) * KV_STRIDE;
        #pragma unroll
        for (unsigned int m = 0u; m < 18u; ++m) q_reg[m] = q[m * 32u + lane];
    }
    #pragma unroll
    for (unsigned int m = 0u; m < 16u; ++m) ctx_reg[m] = 0.0f;

    __shared__ __align__(16) float sm_kv[4][KV_STRIDE];
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (unsigned int k0 = ks; k0 < ke; k0 += 4u) {
        unsigned int k_cnt = (k0 + 4u <= ke) ? 4u : (ke - k0);
        unsigned int total_f4 = k_cnt * KV_F4;
        if (kv_mode == 0u) {
            for (unsigned int idx = tid; idx < total_f4; idx += 256u) {
                unsigned int kk = idx / KV_F4;
                unsigned int f4 = idx - kk * KV_F4;
                unsigned int tok_idx = use_sparse ? sel[k0 + kk] : (k0 + kk);
                const float4* src = reinterpret_cast<const float4*>(kv_cache + (size_t)tok_idx * kv_rb);
                *reinterpret_cast<float4*>(&sm_kv[kk][f4 * 4u]) = __ldg(&src[f4]);
            }
        } else if (kv_mode == 1u) {
            for (unsigned int idx = tid; idx < total_f4; idx += 256u) {
                unsigned int kk = idx / KV_F4;
                unsigned int f4 = idx - kk * KV_F4;
                unsigned int tok_idx = use_sparse ? sel[k0 + kk] : (k0 + kk);
                const uint2* src = reinterpret_cast<const uint2*>(kv_cache + (size_t)tok_idx * kv_rb);
                uint2 w = __ldg(&src[f4]);
                *reinterpret_cast<float4*>(&sm_kv[kk][f4 * 4u]) = make_float4(
                    l3_bf16_to_f32((unsigned short)(w.x & 0xffffu)),
                    l3_bf16_to_f32((unsigned short)(w.x >> 16)),
                    l3_bf16_to_f32((unsigned short)(w.y & 0xffffu)),
                    l3_bf16_to_f32((unsigned short)(w.y >> 16))
                );
            }
        } else {
            for (unsigned int idx = tid; idx < total_f4; idx += 256u) {
                unsigned int kk = idx / KV_F4;
                unsigned int f4 = idx - kk * KV_F4;
                unsigned int tok_idx = use_sparse ? sel[k0 + kk] : (k0 + kk);
                const unsigned char* row = kv_cache + (size_t)tok_idx * kv_rb;
                if (f4 < 128u) {
                    float sc = __ldg(reinterpret_cast<const float*>(row + KVL + ROPE * 2u));
                    unsigned int wb = __ldg(reinterpret_cast<const unsigned int*>(row) + f4);
                    float2 p0, p1;
                    l3_decode_e4m3x4(wb, p0, p1);
                    *reinterpret_cast<float4*>(&sm_kv[kk][f4 * 4u]) =
                        make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc);
                } else {
                    unsigned int rf4 = f4 - 128u;
                    uint2 w = __ldg(reinterpret_cast<const uint2*>(row + KVL) + rf4);
                    *reinterpret_cast<float4*>(&sm_kv[kk][f4 * 4u]) = make_float4(
                        l3_bf16_to_f32((unsigned short)(w.x & 0xffffu)),
                        l3_bf16_to_f32((unsigned short)(w.x >> 16)),
                        l3_bf16_to_f32((unsigned short)(w.y & 0xffffu)),
                        l3_bf16_to_f32((unsigned short)(w.y >> 16))
                    );
                }
            }
        }
        __syncthreads();

        if (valid) {
            for (unsigned int kk = 0u; kk < k_cnt; ++kk) {
                const float* kv = sm_kv[kk];
                float dot = 0.0f;
                #pragma unroll
                for (unsigned int m = 0u; m < 18u; ++m) {
                    dot = fmaf(q_reg[m], kv[m * 32u + lane], dot);
                }
                dot = l3_warp_sum(dot) * scale;
                float new_max = fmaxf(m_max, dot);
                float alpha = (k0 == ks && kk == 0u) ? 0.0f : expf(m_max - new_max);
                float w = expf(dot - new_max);
                l_sum = l_sum * alpha + w;
                m_max = new_max;
                #pragma unroll
                for (unsigned int m = 0u; m < 16u; ++m) {
                    ctx_reg[m] = fmaf(w, kv[m * 32u + lane], ctx_reg[m] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (!valid) return;
    size_t slot = ((size_t)b * local_nh + hi) * n_splits + sp;
    float* dst = part_ctx + slot * KVL;
    #pragma unroll
    for (unsigned int m = 0u; m < 16u; ++m) {
        dst[m * 32u + lane] = ctx_reg[m];
    }
    if (lane == 0u) {
        part_ml[slot * 2u] = m_max;
        part_ml[slot * 2u + 1u] = l_sum;
    }
}

// Split-K stage 1 for DSpark bidirectional SWA MLA (`kvlora=512, rope=64, v_dim=128`).
// Grid: ((local_nh + 7) / 8, block_len, n_splits), Block: (256, 1, 1)
extern "C" __global__ void l3_dspark_mla_attn_gate_d512_splitk_s1(
    const float* __restrict__ q_abs_rot,
    const float* __restrict__ swa_kv_cache,
    const float* __restrict__ draft_kv,
    float* __restrict__ part_ctx,
    float* __restrict__ part_ml,
    unsigned int ctx_pos,
    unsigned int swa_window,
    unsigned int block_len,
    unsigned int local_nh,
    unsigned int n_splits,
    float scale
) {
    constexpr unsigned int KVL = 512u;
    constexpr unsigned int KV_STRIDE = 576u;
    constexpr unsigned int KV_F4 = 144u;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int hi = blockIdx.x * 8u + warp;
    unsigned int b = blockIdx.y;
    unsigned int sp = blockIdx.z;
    bool valid = (hi < local_nh);

    unsigned int n_ctx = (ctx_pos < swa_window) ? ctx_pos : swa_window;
    unsigned int win_start = ctx_pos - n_ctx;
    unsigned int total_kv = n_ctx + block_len;
    unsigned int chunk = (total_kv + n_splits - 1u) / n_splits;
    unsigned int ks = sp * chunk;
    unsigned int ke = (ks + chunk < total_kv) ? (ks + chunk) : total_kv;
    if (ks >= ke) {
        if (valid && lane == 0u) {
            size_t slot = ((size_t)b * local_nh + hi) * n_splits + sp;
            part_ml[slot * 2u] = -3.402823466e+38f;
            part_ml[slot * 2u + 1u] = 0.0f;
        }
        return;
    }

    float q_reg[18];
    float ctx_reg[16];
    if (valid) {
        const float* q = q_abs_rot + ((size_t)b * local_nh + hi) * KV_STRIDE;
        #pragma unroll
        for (unsigned int m = 0u; m < 18u; ++m) q_reg[m] = q[m * 32u + lane];
    }
    #pragma unroll
    for (unsigned int m = 0u; m < 16u; ++m) ctx_reg[m] = 0.0f;

    __shared__ __align__(16) float sm_kv[4][KV_STRIDE];
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (unsigned int k0 = ks; k0 < ke; k0 += 4u) {
        unsigned int k_cnt = (k0 + 4u <= ke) ? 4u : (ke - k0);
        unsigned int total_f4 = k_cnt * KV_F4;
        for (unsigned int idx = tid; idx < total_f4; idx += 256u) {
            unsigned int kk = idx / KV_F4;
            unsigned int f4 = idx - kk * KV_F4;
            unsigned int k = k0 + kk;
            const float* kv_row = (k < n_ctx)
                ? (swa_kv_cache + (size_t)((win_start + k) % swa_window) * KV_STRIDE)
                : (draft_kv + (size_t)(k - n_ctx) * KV_STRIDE);
            const float4* src = reinterpret_cast<const float4*>(kv_row);
            *reinterpret_cast<float4*>(&sm_kv[kk][f4 * 4u]) = __ldg(&src[f4]);
        }
        __syncthreads();

        if (valid) {
            for (unsigned int kk = 0u; kk < k_cnt; ++kk) {
                const float* kv = sm_kv[kk];
                float dot = 0.0f;
                #pragma unroll
                for (unsigned int m = 0u; m < 18u; ++m) {
                    dot = fmaf(q_reg[m], kv[m * 32u + lane], dot);
                }
                dot = l3_warp_sum(dot) * scale;
                float new_max = fmaxf(m_max, dot);
                float alpha = (k0 == ks && kk == 0u) ? 0.0f : expf(m_max - new_max);
                float w = expf(dot - new_max);
                l_sum = l_sum * alpha + w;
                m_max = new_max;
                #pragma unroll
                for (unsigned int m = 0u; m < 16u; ++m) {
                    ctx_reg[m] = fmaf(w, kv[m * 32u + lane], ctx_reg[m] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (!valid) return;
    size_t slot = ((size_t)b * local_nh + hi) * n_splits + sp;
    float* dst = part_ctx + slot * KVL;
    #pragma unroll
    for (unsigned int m = 0u; m < 16u; ++m) {
        dst[m * 32u + lane] = ctx_reg[m];
    }
    if (lane == 0u) {
        part_ml[slot * 2u] = m_max;
        part_ml[slot * 2u + 1u] = l_sum;
    }
}

// Shared Split-K stage 2 for CSA & DSpark MLA (`kvlora=512, v_dim=128, n_splits <= 16`).
// Merges partial online-softmax accumulators, applies sigmoid head gate, and absorbs `w_vc`.
// Grid: (local_nh, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_mla_splitk_reduce_wvc_d512(
    const float* __restrict__ part_ctx,
    const float* __restrict__ part_ml,
    const unsigned short* __restrict__ w_vc,
    const float* __restrict__ g_head,
    float* __restrict__ out,
    unsigned int local_nh,
    unsigned int n_splits
) {
    constexpr unsigned int KVL = 512u;
    constexpr unsigned int VD = 128u;
    unsigned int hi = blockIdx.x;
    unsigned int b = blockIdx.y;
    unsigned int tid = threadIdx.x;

    size_t base = ((size_t)b * local_nh + hi) * n_splits;
    float m_max = -3.402823466e+38f;
    for (unsigned int sp = 0u; sp < n_splits; ++sp) {
        if (part_ml[(base + sp) * 2u + 1u] > 0.0f) {
            m_max = fmaxf(m_max, part_ml[(base + sp) * 2u]);
        }
    }
    float l_sum = 0.0f;
    float scales[16];
    for (unsigned int sp = 0u; sp < n_splits; ++sp) {
        float ml = part_ml[(base + sp) * 2u + 1u];
        float sc = (ml > 0.0f) ? expf(part_ml[(base + sp) * 2u] - m_max) : 0.0f;
        scales[sp] = sc;
        l_sum += ml * sc;
    }
    float factor = l3_sigmoid(g_head[(size_t)b * local_nh + hi]) / l_sum;

    __shared__ float sm_ctx[KVL];
    for (unsigned int i = tid; i < KVL; i += 128u) {
        float acc = 0.0f;
        for (unsigned int sp = 0u; sp < n_splits; ++sp) {
            if (scales[sp] > 0.0f) {
                acc = fmaf(scales[sp], part_ctx[(base + sp) * KVL + i], acc);
            }
        }
        sm_ctx[i] = acc * factor;
    }
    __syncthreads();

    const unsigned short* wvc_h = w_vc + (size_t)hi * KVL * VD;
    float* o_row = out + ((size_t)b * local_nh + hi) * VD;
    float acc = 0.0f;
    for (unsigned int r = 0u; r < KVL; ++r) {
        acc = fmaf(sm_ctx[r], l3_bf16_to_f32(__ldg(&wvc_h[(size_t)r * VD + tid])), acc);
    }
    o_row[tid] = acc;
}

// Time-parallel fused KDA Conv1D (ksz=4) + SiLU + L2 Q/K norm + decay/beta prep (`head_dim = 128`).
// Replaces serial 33-CTA `l3_kda_conv1d_silu_qkv_batch` + `l3_kda_prep_d128` during prefill,
// eliminating two intermediate DRAM passes while preserving bit-exact FMA order.
// Grid: (num_heads, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_kda_conv1d_prep_d128(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const unsigned short* __restrict__ qw_bf16,
    const unsigned short* __restrict__ kw_bf16,
    const unsigned short* __restrict__ vw_bf16,
    const float* __restrict__ q_state,
    const float* __restrict__ k_state,
    const float* __restrict__ v_state,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ f,
    float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    unsigned int num_heads,
    float lower_bound
) {
    unsigned int h = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int j = threadIdx.x;
    unsigned int channels = num_heads * 128u;
    unsigned int c = h * 128u + j;
    size_t base = (size_t)t * channels + c;

    auto conv_one = [&](const float* x, const unsigned short* w, const float* st) -> float {
        uint2 wv = __ldg(reinterpret_cast<const uint2*>(w + (size_t)c * 4u));
        float w0 = l3_bf16_to_f32((unsigned short)(wv.x & 0xffffu));
        float w1 = l3_bf16_to_f32((unsigned short)(wv.x >> 16));
        float w2 = l3_bf16_to_f32((unsigned short)(wv.y & 0xffffu));
        float w3 = l3_bf16_to_f32((unsigned short)(wv.y >> 16));
        float xt = __ldg(&x[base]);
        float s2 = (t >= 1u) ? __ldg(&x[(size_t)(t - 1u) * channels + c]) : __ldg(&st[(size_t)c * 3u + 2u]);
        float s1 = (t >= 2u) ? __ldg(&x[(size_t)(t - 2u) * channels + c]) : __ldg(&st[(size_t)c * 3u + (1u + t)]);
        float s0 = (t >= 3u) ? __ldg(&x[(size_t)(t - 3u) * channels + c]) : __ldg(&st[(size_t)c * 3u + t]);
        return l3_silu(fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3))));
    };

    float qv = conv_one(q_in, qw_bf16, q_state);
    float kv = conv_one(k_in, kw_bf16, k_state);
    float vv = conv_one(v_in, vw_bf16, v_state);

    __shared__ float sred[8];
    float qsq = l3_warp_sum(qv * qv);
    float ksq = l3_warp_sum(kv * kv);
    if ((j & 31u) == 0u) {
        sred[j >> 5] = qsq;
        sred[4u + (j >> 5)] = ksq;
    }
    __syncthreads();

    float qt = (sred[0] + sred[1]) + (sred[2] + sred[3]);
    float kt = (sred[4] + sred[5]) + (sred[6] + sred[7]);
    q_out[base] = qv * (rsqrtf(qt + 1e-6f) * rsqrtf(128.0f));
    k_out[base] = kv * rsqrtf(kt + 1e-6f);
    v_out[base] = vv;

    float a_exp = expf(a_log[h]);
    float gk = lower_bound * l3_sigmoid(a_exp * (f[base] + dt_bias[c]));
    f[base] = expf(gk);

    if (j == 0u) {
        b_raw[(size_t)t * num_heads + h] = l3_sigmoid(b_raw[(size_t)t * num_heads + h]);
    }
}

// Updates Conv1D (`ksz=4`, `hist=3`) tail state for Q, K, and V after `l3_kda_conv1d_prep_d128`.
// Grid: ((channels + 255) / 256, 3, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_kda_conv1d_save_state(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ q_state,
    float* __restrict__ k_state,
    float* __restrict__ v_state,
    unsigned int batch,
    unsigned int channels
) {
    unsigned int c = blockIdx.x * 256u + threadIdx.x;
    if (c >= channels || batch == 0u) return;
    unsigned int which = blockIdx.y;
    const float* x = (which == 0u) ? q_in : ((which == 1u) ? k_in : v_in);
    float* st = (which == 0u) ? q_state : ((which == 1u) ? k_state : v_state);
    float* dst = st + (size_t)c * 3u;
    if (batch >= 3u) {
        dst[0] = x[(size_t)(batch - 3u) * channels + c];
        dst[1] = x[(size_t)(batch - 2u) * channels + c];
        dst[2] = x[(size_t)(batch - 1u) * channels + c];
    } else if (batch == 2u) {
        dst[0] = dst[2];
        dst[1] = x[c];
        dst[2] = x[(size_t)channels + c];
    } else {
        dst[0] = dst[1];
        dst[1] = dst[2];
        dst[2] = x[c];
    }
}

// Fused BF16 residual add + RMSNorm + per-128-group E4M3 activation quantization (`dim % 128 == 0`).
// Eliminates the separate `l3_act_quant_fp8_g128` global read pass after every prefill AllReduce
// while writing identical `normed`, `x_e4m3`, and `x_scales` in one kernel launch.
// Grid: (batch, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_add_residual_bf16_rmsnorm_quant_e4m3_batch(
    float* __restrict__ hidden,
    const unsigned short* __restrict__ src_bf16,
    const unsigned short* __restrict__ w_bf16,
    float* __restrict__ normed,
    unsigned char* __restrict__ x_e4m3,
    float* __restrict__ x_scales,
    unsigned int dim,
    float eps
) {
    __shared__ float warp_s[8];
    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int n_groups = dim >> 7;

    float4* h4 = reinterpret_cast<float4*>(hidden + (size_t)b * dim);
    const uint2* s4 = reinterpret_cast<const uint2*>(src_bf16 + (size_t)b * dim);
    const uint2* w4 = reinterpret_cast<const uint2*>(w_bf16);
    float4* n4 = reinterpret_cast<float4*>(normed + (size_t)b * dim);
    unsigned int* q4 = reinterpret_cast<unsigned int*>(x_e4m3 + (size_t)b * dim);
    float* sc_row = x_scales + (size_t)b * n_groups;

    // Cache up to 4 groups per warp (dim <= 4096) in registers to avoid re-reading `hidden`.
    float4 reg[4];
    float ss = 0.0f;
    unsigned int k = 0u;
    for (unsigned int g = warp; g < n_groups; g += 8u, ++k) {
        unsigned int idx = g * 32u + lane;
        float4 hv = h4[idx];
        uint2 sv = s4[idx];
        float4 v = make_float4(
            hv.x + l3_bf16_to_f32((unsigned short)(sv.x & 0xffffu)),
            hv.y + l3_bf16_to_f32((unsigned short)(sv.x >> 16)),
            hv.z + l3_bf16_to_f32((unsigned short)(sv.y & 0xffffu)),
            hv.w + l3_bf16_to_f32((unsigned short)(sv.y >> 16))
        );
        h4[idx] = v;
        if (k < 4u) reg[k] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }

    ss = l3_warp_sum(ss);
    if (lane == 0u) warp_s[warp] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_s[w];
        warp_s[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = warp_s[0];

    k = 0u;
    for (unsigned int g = warp; g < n_groups; g += 8u, ++k) {
        unsigned int idx = g * 32u + lane;
        float4 v = (k < 4u) ? reg[k] : h4[idx];
        uint2 wv = __ldg(&w4[idx]);
        float4 nv = make_float4(
            v.x * inv * l3_bf16_to_f32((unsigned short)(wv.x & 0xffffu)),
            v.y * inv * l3_bf16_to_f32((unsigned short)(wv.x >> 16)),
            v.z * inv * l3_bf16_to_f32((unsigned short)(wv.y & 0xffffu)),
            v.w * inv * l3_bf16_to_f32((unsigned short)(wv.y >> 16))
        );
        n4[idx] = nv;

        float m = fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w)));
        m = l3_warp_max(m);
        float scale = (m > 0.0f) ? (m / 448.0f) : 1.0f;
        float inv_q = (m > 0.0f) ? (448.0f / m) : 0.0f;
        if (lane == 0u) sc_row[g] = scale;
        unsigned char b0 = l3_f32_to_e4m3_u8(nv.x * inv_q);
        unsigned char b1 = l3_f32_to_e4m3_u8(nv.y * inv_q);
        unsigned char b2 = l3_f32_to_e4m3_u8(nv.z * inv_q);
        unsigned char b3 = l3_f32_to_e4m3_u8(nv.w * inv_q);
        q4[idx] = (unsigned int)b0 | ((unsigned int)b1 << 8) | ((unsigned int)b2 << 16) | ((unsigned int)b3 << 24);
    }
}

// ============================================================================
// 15. Phase 7D Long-Context Decode: Multi-Query CSA Indexer, KDA Replay & DSpark Fill
// ============================================================================

// Multi-query Blackwell `m16n8k16` BF16 Tensor Core CSA indexer scoring (`index_n_heads=32, index_head_dim=128`).
// Loads each 64-block `pooled_keys` tile ONCE into shared memory and scores all `qb` verify query
// tokens (`1 <= qb <= 16`) against it, cutting long-context pooled_keys DRAM reads by `qb`x (6x-16x).
// Grid: ((active_blocks + 255) / 256, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_csa_indexer_score_blocks_tc_batch(
    const float* __restrict__ iq,
    const float* __restrict__ iw,
    const unsigned char* __restrict__ pooled_keys,
    float* __restrict__ block_scores,
    unsigned int pos,
    unsigned int ratio,
    unsigned int max_blocks,
    unsigned int active_blocks,
    unsigned int qb,
    unsigned int kv_mode
) {
    constexpr unsigned int INH = 32u;
    constexpr unsigned int IDIM = 128u;
    constexpr unsigned int G8_PER_ROW = 16u;
    constexpr unsigned int SM_STRIDE = 136u;

    __shared__ __align__(16) unsigned short smem_q[INH][SM_STRIDE];
    __shared__ __align__(16) unsigned short smem_k[64][SM_STRIDE];
    __shared__ float smem_iw[INH];
    __shared__ float smem_out[2][64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int wh = warp >> 1;
    unsigned int wb = warp & 1u;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_p = (lane & 3u) << 1;

    unsigned int blk_group_base = blockIdx.x * 256u;
    if (blk_group_base >= active_blocks) return;

    size_t pk_rb = l3_pk_row_bytes(IDIM, kv_mode);
    unsigned int h0 = wh * 16u + g;
    unsigned int h1 = h0 + 8u;
    unsigned int lane_col = (lane & 3u) << 1;
    unsigned int max_complete = (pos + qb) / ratio;

    for (unsigned int sub = 0u; sub < 4u; ++sub) {
        unsigned int b0 = blk_group_base + sub * 64u;
        if (b0 >= active_blocks) break;

        // Load 64 pooled keys ONCE across all `qb` query tokens.
        for (unsigned int idx = tid; idx < 64u * G8_PER_ROW; idx += 128u) {
            unsigned int kk = idx >> 4;
            unsigned int g8 = idx & 15u;
            unsigned int blk = b0 + kk;
            uint4 kb = make_uint4(0u, 0u, 0u, 0u);
            if (blk < max_complete && blk < active_blocks) {
                const unsigned char* row = pooled_keys + (size_t)blk * pk_rb;
                if (kv_mode == 0u) {
                    const float4* pf = reinterpret_cast<const float4*>(row + g8 * 32u);
                    float4 v0 = __ldg(&pf[0]);
                    float4 v1 = __ldg(&pf[1]);
                    kb.x = l3_pack_bf16x2(v0.x, v0.y);
                    kb.y = l3_pack_bf16x2(v0.z, v0.w);
                    kb.z = l3_pack_bf16x2(v1.x, v1.y);
                    kb.w = l3_pack_bf16x2(v1.z, v1.w);
                } else if (kv_mode == 1u) {
                    kb = __ldg(reinterpret_cast<const uint4*>(row + g8 * 16u));
                } else {
                    float sc = __ldg(reinterpret_cast<const float*>(row + IDIM));
                    const unsigned int* pw = reinterpret_cast<const unsigned int*>(row) + g8 * 2u;
                    float2 p0, p1, p2, p3;
                    l3_decode_e4m3x4(__ldg(&pw[0]), p0, p1);
                    l3_decode_e4m3x4(__ldg(&pw[1]), p2, p3);
                    kb.x = l3_pack_bf16x2(p0.x * sc, p0.y * sc);
                    kb.y = l3_pack_bf16x2(p1.x * sc, p1.y * sc);
                    kb.z = l3_pack_bf16x2(p2.x * sc, p2.y * sc);
                    kb.w = l3_pack_bf16x2(p3.x * sc, p3.y * sc);
                }
            }
            *reinterpret_cast<uint4*>(&smem_k[kk][g8 * 8u]) = kb;
        }
        __syncthreads();

        for (unsigned int t = 0u; t < qb; ++t) {
            unsigned int complete = (pos + t + 1u) / ratio;
            for (unsigned int idx = tid; idx < INH * G8_PER_ROW; idx += 128u) {
                unsigned int hh = idx >> 4;
                unsigned int g8 = idx & 15u;
                const float4* qf = reinterpret_cast<const float4*>(iq + ((size_t)t * INH + hh) * IDIM + g8 * 8u);
                float4 v0 = __ldg(&qf[0]);
                float4 v1 = __ldg(&qf[1]);
                uint4 packed;
                packed.x = l3_pack_bf16x2(v0.x, v0.y);
                packed.y = l3_pack_bf16x2(v0.z, v0.w);
                packed.z = l3_pack_bf16x2(v1.x, v1.y);
                packed.w = l3_pack_bf16x2(v1.z, v1.w);
                *reinterpret_cast<uint4*>(&smem_q[hh][g8 * 8u]) = packed;
            }
            if (tid < INH) {
                smem_iw[tid] = __ldg(&iw[(size_t)t * INH + tid]);
            }
            __syncthreads();

            float w0 = smem_iw[h0];
            float w1 = smem_iw[h1];
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll
            for (unsigned int d0 = 0u; d0 < IDIM; d0 += 16u) {
                unsigned int ks = d0 + k_p;
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_q[h0][ks]);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_q[h1][ks]);
                unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_q[h0][ks + 8u]);
                unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_q[h1][ks + 8u]);
                #pragma unroll
                for (unsigned int nt = 0u; nt < 4u; ++nt) {
                    unsigned int k_row = wb * 32u + nt * 8u + g;
                    unsigned int b0_m = *reinterpret_cast<const unsigned int*>(&smem_k[k_row][ks]);
                    unsigned int b1_m = *reinterpret_cast<const unsigned int*>(&smem_k[k_row][ks + 8u]);
                    l3_mma_m16n8k16_bf16(acc0[nt], acc1[nt], acc2[nt], acc3[nt], a0, a1, a2, a3, b0_m, b1_m);
                }
            }

            #pragma unroll
            for (unsigned int nt = 0u; nt < 4u; ++nt) {
                float se = fmaxf(acc0[nt], 0.0f) * w0 + fmaxf(acc2[nt], 0.0f) * w1;
                float so = fmaxf(acc1[nt], 0.0f) * w0 + fmaxf(acc3[nt], 0.0f) * w1;
                se += __shfl_xor_sync(0xffffffffu, se, 16);
                se += __shfl_xor_sync(0xffffffffu, se, 8);
                se += __shfl_xor_sync(0xffffffffu, se, 4);
                so += __shfl_xor_sync(0xffffffffu, so, 16);
                so += __shfl_xor_sync(0xffffffffu, so, 8);
                so += __shfl_xor_sync(0xffffffffu, so, 4);
                if (g == 0u) {
                    unsigned int be = wb * 32u + nt * 8u + lane_col;
                    smem_out[wh][be] = se;
                    smem_out[wh][be + 1u] = so;
                }
            }
            __syncthreads();

            if (tid < 64u) {
                unsigned int blk = b0 + tid;
                if (blk < active_blocks && blk < max_blocks) {
                    block_scores[(size_t)t * max_blocks + blk] =
                        (blk < complete) ? (smem_out[0][tid] + smem_out[1][tid]) : -3.402823466e+38f;
                }
            }
            __syncthreads();
        }
    }
}

// Bit-exact KDA `d=128` recurrent state replay from 1-slot `pre_state` -> `out_state` over `keep`
// accepted tokens using saved `(k_conv, v_conv, f, b_raw)`. Eliminates 545 MB/sweep of per-token
// `state_snaps` writes during verify and enables O(1) partial rollback for all `batch = 2..=16`.
// Grid: (num_heads, 1, 1), Block: (512, 1, 1)
extern "C" __global__ void l3_kda_recurrent_d128_replay(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ f,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ pre_state,
    float* __restrict__ out_state,
    unsigned int keep,
    unsigned int num_heads,
    float lower_bound
) {
    constexpr unsigned int D = 128u;
    constexpr unsigned int QTR = 32u;
    unsigned int h = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int j = tid & 127u;
    unsigned int qtr = tid >> 7;
    unsigned int row0 = qtr * QTR;
    unsigned int total_dim = num_heads * D;

    __shared__ float sk[D];
    __shared__ float sv[D];
    __shared__ float sdec[D];
    __shared__ float spred_qtr[4][D];
    __shared__ float sreduce[8];

    const float* src_h = pre_state + (size_t)h * D * D;
    float* dst_h = out_state + (size_t)h * D * D;
    float s_reg[QTR];
    #pragma unroll
    for (unsigned int i = 0u; i < QTR; ++i) {
        s_reg[i] = src_h[(row0 + i) * D + j];
    }

    float a_exp = expf(a_log[h]);
    float dt_j = dt_bias[h * D + j];
    __syncthreads();

    for (unsigned int t = 0u; t < keep; ++t) {
        size_t base = (size_t)t * total_dim + (size_t)h * D;
        if (qtr == 0u) {
            float kv = k[base + j];
            sk[j] = kv;
            sv[j] = v[base + j];
            float gk = lower_bound * l3_sigmoid(a_exp * (f[base + j] + dt_j));
            sdec[j] = expf(gk);

            float ksq = l3_warp_sum(kv * kv);
            if ((j & 31u) == 0u) {
                sreduce[4u + (j >> 5)] = ksq;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float kt = sreduce[4] + sreduce[5] + sreduce[6] + sreduce[7];
            sreduce[1] = rsqrtf(kt + 1e-6f);
            sreduce[2] = l3_sigmoid(b_raw[(size_t)t * num_heads + h]);
        }
        __syncthreads();

        if (qtr == 0u) {
            sk[j] *= sreduce[1];
        }
        float beta = sreduce[2];
        __syncthreads();

        float p_pred = 0.0f;
        #pragma unroll
        for (unsigned int i = 0u; i < QTR; ++i) {
            float val = s_reg[i] * sdec[row0 + i];
            s_reg[i] = val;
            p_pred = fmaf(sk[row0 + i], val, p_pred);
        }
        spred_qtr[qtr][j] = p_pred;
        __syncthreads();
        if (qtr == 0u) {
            float pred = (spred_qtr[0][j] + spred_qtr[1][j]) + (spred_qtr[2][j] + spred_qtr[3][j]);
            spred_qtr[0][j] = beta * (sv[j] - pred);
        }
        __syncthreads();

        float delta_j = spred_qtr[0][j];
        #pragma unroll
        for (unsigned int i = 0u; i < QTR; ++i) {
            s_reg[i] = fmaf(sk[row0 + i], delta_j, s_reg[i]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int i = 0u; i < QTR; ++i) {
        dst_h[(row0 + i) * D + j] = s_reg[i];
    }
}

// Broadcasts cached DSpark `mask_embed[hidden]` into `hidden[1..block, hidden]` so `dspark_draft_gpu`
// only embeds and AllReduces the single `last_token` row (5x smaller embed AllReduce).
// Grid: ((hidden + 255) / 256, block - 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_dspark_fill_mask_rows(
    const float* __restrict__ mask_embed,
    float* __restrict__ hidden,
    unsigned int hidden_size
) {
    unsigned int i = blockIdx.x * 256u + threadIdx.x;
    if (i < hidden_size) {
        hidden[(size_t)(blockIdx.y + 1u) * hidden_size + i] = mask_embed[i];
    }
}

// DeepSeek-V4.1-Flash ahead-of-time Blackwell (sm_121a) CUDA kernels.
//
// Optimized for GB10 unified memory bandwidth (273 GB/s):
// - 128-bit vectorized `uint4` / `float4` loads with 4 warps (128 threads) per block for
//   MXFP4, 2D FP8, and BF16 GEMVs,
// - Fused device-driven routed MoE (`ds_mxfp4_gate_up_silu_routed` + `ds_mxfp4_down_routed`)
//   with zero host round-trips and zero atomics,
// - 2D FP8 `ds_grouped_wo_a_fp8` with in-register exact BF16 rounding (4x less VRAM & traffic),
// - Register-resident 128-thread `float4` sparse attention reading `(win_kv, comp_kv)` directly
//   with zero `kv_gather` copy and zero global memory writes inside the KV loop,
// - GPU-resident lagged mHC Sinkhorn-Knopp (`ds_hc_mixes`), router (`ds_router_choose`),
//   compressor pooling (`ds_compressor_pool`), and embedding lookup (`ds_embed_replicate`).
//
// All helpers are prefixed with `ds_` because `build.rs` includes every `kernels/*.cu`
// into a single translation unit.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <mma.h>
#include <stdint.h>

__device__ __forceinline__ float ds_bf16_to_f32(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

// Exact round-to-nearest-even f32 -> bf16 -> f32 (matches `dluth_core::bf16_to_f32(f32_to_bf16(x))`).
__device__ __forceinline__ float ds_bf16_round_f32(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return __uint_as_float((u | 0x00400000u) & 0xffff0000u);
    }
    unsigned int r = u + 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(r & 0xffff0000u);
}

__device__ __forceinline__ float ds_e8m0_to_f32(unsigned char code) {
    if (code == 0xffu) return NAN;
    if (code == 0u) return ldexpf(1.0f, -127);
    return __uint_as_float((unsigned int)code << 23);
}

// Native Blackwell (sm_121a) E2M1 FP4x8 -> 4x float2 decode (exact bit-for-bit match to E2M1).
__device__ __forceinline__ void ds_decode_e2m1x8(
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

// Native Blackwell (sm_121a) E4M3 FP8x4 -> 2x float2 decode from one 32-bit word.
__device__ __forceinline__ void ds_decode_e4m3x4(unsigned int word, float2& p0, float2& p1) {
    unsigned short lo = (unsigned short)(word & 0xffffu);
    unsigned short hi = (unsigned short)(word >> 16);
    unsigned int h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    p0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    p1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
}

__device__ __forceinline__ float2 ds_decode_e4m3x2(unsigned char a, unsigned char b) {
    unsigned short packed = (unsigned short)a | ((unsigned short)b << 8);
    unsigned int h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// Exact UE8M0 ceiling power-of-two scale matching `dluth_core::f32_to_ue8m0_ceil`.
__device__ __forceinline__ float ds_ue8m0_ceil_f32(float x) {
    if (!(x > 0.0f)) return ldexpf(1.0f, -127);
    unsigned int bits = __float_as_uint(x);
    unsigned int exp = (bits >> 23) & 0xffu;
    unsigned int mant = bits & 0x7fffffu;
    if (exp == 0xffu) return ldexpf(1.0f, 127);
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) return ldexpf(1.0f, -127);
    return __uint_as_float(exp << 23);
}

__device__ __forceinline__ unsigned char ds_f32_pow2_to_ue8m0(float s) {
    return (unsigned char)((__float_as_uint(s) >> 23) & 0xffu);
}

// Exact E4M3 round-to-nearest-even f32 -> u8 (hardware Blackwell `cvt.rn.satfinite.e4m3x2.f32`).
__device__ __forceinline__ unsigned char ds_f32_to_e4m3_u8(float x) {
    unsigned short packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(x), "f"(0.0f));
    return (unsigned char)(packed & 0xffu);
}

// Native Blackwell (sm_121a) FP8 E4M3 x E4M3 -> FP32 Tensor Core MMA (`m16n8k32`).
__device__ __forceinline__ void ds_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    float z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(z), "f"(z), "f"(z), "f"(z)
    );
}

// Exact E4M3 round-to-nearest-even quantize-and-dequantize (matches `dluth_core::f32_to_e4m3`).
__device__ __forceinline__ float ds_quant_e4m3_f32(float x) {
    if (!isfinite(x)) return x;
    float ax = fabsf(x);
    if (ax == 0.0f) return 0.0f;
    float clamped = fminf(ax, 448.0f);
    unsigned short packed;
    float2 pair = make_float2(clamped, 0.0f);
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(pair.x), "f"(pair.y));
    float2 back = ds_decode_e4m3x2((unsigned char)(packed & 0xffu), 0u);
    return copysignf(back.x, x);
}

// Exact E2M1 round-to-nearest-even quantize-and-dequantize (matches `dluth_core::f32_to_e2m1`).
__device__ __forceinline__ float ds_quant_e2m1_f32(float x) {
    float ax = fabsf(x);
    float q;
    if (ax <= 0.25f) {
        q = 0.0f;
    } else if (ax < 0.75f) {
        q = 0.5f;
    } else if (ax <= 1.25f) {
        q = 1.0f;
    } else if (ax < 1.75f) {
        q = 1.5f;
    } else if (ax <= 2.5f) {
        q = 2.0f;
    } else if (ax < 3.5f) {
        q = 3.0f;
    } else if (ax <= 5.0f) {
        q = 4.0f;
    } else {
        q = 6.0f;
    }
    return copysignf(q, x);
}

// Dot product of 32 MXFP4 weights (one 128-bit `uint4` load) with 8 `float4` activations.
__device__ __forceinline__ float ds_dot_mxfp4_block32(const uint4& cw, const float4* xb) {
    float2 p0, p1, p2, p3;
    float s = 0.0f;
    {
        ds_decode_e2m1x8(cw.x, p0, p1, p2, p3);
        float4 x0 = __ldg(&xb[0]);
        float4 x1 = __ldg(&xb[1]);
        s = fmaf(p0.x, x0.x, s); s = fmaf(p0.y, x0.y, s);
        s = fmaf(p1.x, x0.z, s); s = fmaf(p1.y, x0.w, s);
        s = fmaf(p2.x, x1.x, s); s = fmaf(p2.y, x1.y, s);
        s = fmaf(p3.x, x1.z, s); s = fmaf(p3.y, x1.w, s);
    }
    {
        ds_decode_e2m1x8(cw.y, p0, p1, p2, p3);
        float4 x2 = __ldg(&xb[2]);
        float4 x3 = __ldg(&xb[3]);
        s = fmaf(p0.x, x2.x, s); s = fmaf(p0.y, x2.y, s);
        s = fmaf(p1.x, x2.z, s); s = fmaf(p1.y, x2.w, s);
        s = fmaf(p2.x, x3.x, s); s = fmaf(p2.y, x3.y, s);
        s = fmaf(p3.x, x3.z, s); s = fmaf(p3.y, x3.w, s);
    }
    {
        ds_decode_e2m1x8(cw.z, p0, p1, p2, p3);
        float4 x4 = __ldg(&xb[4]);
        float4 x5 = __ldg(&xb[5]);
        s = fmaf(p0.x, x4.x, s); s = fmaf(p0.y, x4.y, s);
        s = fmaf(p1.x, x4.z, s); s = fmaf(p1.y, x4.w, s);
        s = fmaf(p2.x, x5.x, s); s = fmaf(p2.y, x5.y, s);
        s = fmaf(p3.x, x5.z, s); s = fmaf(p3.y, x5.w, s);
    }
    {
        ds_decode_e2m1x8(cw.w, p0, p1, p2, p3);
        float4 x6 = __ldg(&xb[6]);
        float4 x7 = __ldg(&xb[7]);
        s = fmaf(p0.x, x6.x, s); s = fmaf(p0.y, x6.y, s);
        s = fmaf(p1.x, x6.z, s); s = fmaf(p1.y, x6.w, s);
        s = fmaf(p2.x, x7.x, s); s = fmaf(p2.y, x7.y, s);
        s = fmaf(p3.x, x7.z, s); s = fmaf(p3.y, x7.w, s);
    }
    return s;
}

// Dot product of 32 FP8 E4M3 weights (two 128-bit `uint4` loads) with 8 `float4` activations.
__device__ __forceinline__ float ds_dot_fp8_block32(const uint4& v0, const uint4& v1, const float4* xb) {
    float2 p0, p1;
    float s = 0.0f;
    {
        float4 x0 = __ldg(&xb[0]);
        ds_decode_e4m3x4(v0.x, p0, p1);
        s = fmaf(p0.x, x0.x, s); s = fmaf(p0.y, x0.y, s);
        s = fmaf(p1.x, x0.z, s); s = fmaf(p1.y, x0.w, s);
    }
    {
        float4 x1 = __ldg(&xb[1]);
        ds_decode_e4m3x4(v0.y, p0, p1);
        s = fmaf(p0.x, x1.x, s); s = fmaf(p0.y, x1.y, s);
        s = fmaf(p1.x, x1.z, s); s = fmaf(p1.y, x1.w, s);
    }
    {
        float4 x2 = __ldg(&xb[2]);
        ds_decode_e4m3x4(v0.z, p0, p1);
        s = fmaf(p0.x, x2.x, s); s = fmaf(p0.y, x2.y, s);
        s = fmaf(p1.x, x2.z, s); s = fmaf(p1.y, x2.w, s);
    }
    {
        float4 x3 = __ldg(&xb[3]);
        ds_decode_e4m3x4(v0.w, p0, p1);
        s = fmaf(p0.x, x3.x, s); s = fmaf(p0.y, x3.y, s);
        s = fmaf(p1.x, x3.z, s); s = fmaf(p1.y, x3.w, s);
    }
    {
        float4 x4 = __ldg(&xb[4]);
        ds_decode_e4m3x4(v1.x, p0, p1);
        s = fmaf(p0.x, x4.x, s); s = fmaf(p0.y, x4.y, s);
        s = fmaf(p1.x, x4.z, s); s = fmaf(p1.y, x4.w, s);
    }
    {
        float4 x5 = __ldg(&xb[5]);
        ds_decode_e4m3x4(v1.y, p0, p1);
        s = fmaf(p0.x, x5.x, s); s = fmaf(p0.y, x5.y, s);
        s = fmaf(p1.x, x5.z, s); s = fmaf(p1.y, x5.w, s);
    }
    {
        float4 x6 = __ldg(&xb[6]);
        ds_decode_e4m3x4(v1.z, p0, p1);
        s = fmaf(p0.x, x6.x, s); s = fmaf(p0.y, x6.y, s);
        s = fmaf(p1.x, x6.z, s); s = fmaf(p1.y, x6.w, s);
    }
    {
        float4 x7 = __ldg(&xb[7]);
        ds_decode_e4m3x4(v1.w, p0, p1);
        s = fmaf(p0.x, x7.x, s); s = fmaf(p0.y, x7.y, s);
        s = fmaf(p1.x, x7.z, s); s = fmaf(p1.y, x7.w, s);
    }
    return s;
}

// Looks up BF16 token embedding and replicates it across `hc_mult` streams on GPU.
// Grid: `((hidden + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_embed_replicate(
    const unsigned short* embed_table,
    float* streams,
    unsigned int token,
    unsigned int hc_mult,
    unsigned int hidden
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hidden) return;
    float v = ds_bf16_to_f32(embed_table[(size_t)token * hidden + j]);
    for (unsigned int s = 0; s < hc_mult; ++s) {
        streams[(size_t)s * hidden + j] = v;
    }
}

// Batched embedding lookup + stream replication + identity `hc_pre_a` init for `batch` tokens.
// Grid: `((hidden + 255) / 256, batch, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_embed_replicate_batch(
    const unsigned short* embed_table,
    const unsigned int* tokens,
    const float* identity_pre,
    float* streams,
    float* hc_pre_a,
    unsigned int hc_mult,
    unsigned int hidden
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tok = blockIdx.y;
    if (j < hc_mult) {
        hc_pre_a[(size_t)tok * hc_mult + j] = identity_pre[j];
    }
    if (j >= hidden) return;
    unsigned int token = tokens[tok];
    float v = ds_bf16_to_f32(embed_table[(size_t)token * hidden + j]);
    float* dst = streams + (size_t)tok * hc_mult * hidden;
    for (unsigned int s = 0; s < hc_mult; ++s) {
        dst[(size_t)s * hidden + j] = v;
    }
}

// Scales an f32 vector in-place by `scale`.
// Grid: `((n + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_scale_f32(float* x, unsigned int n, float scale) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

// Out-of-place block-32 UE8M0 FP8 activation quantize + pack (`floor = 1e-4`).
// Writes packed E4M3 bytes (`out_e4m3`), per-block f32 power-of-two scales (`out_scales`),
// and optionally dequantized f32 (`out_f32`, when non-null) in a single pass with zero `copy_dto_d`.
// Grid: `(n / 32, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_act_quant_fp8_pack(
    const float* __restrict__ x,
    unsigned char* __restrict__ out_e4m3,
    float* __restrict__ out_scales,
    float* __restrict__ out_f32,
    unsigned int n
) {
    unsigned int g = blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int idx = g * 32u + lane;
    if (idx >= n) return;
    float v = __ldg(&x[idx]);
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float scale = ds_ue8m0_ceil_f32(fmaxf(amax, 1e-4f) / 448.0f);
    unsigned char qb = ds_f32_to_e4m3_u8(v / scale);
    out_e4m3[idx] = qb;
    if (lane == 0u) out_scales[g] = scale;
    if (out_f32 != nullptr) {
        float2 back = ds_decode_e4m3x2(qb, 0u);
        out_f32[idx] = back.x * scale;
    }
}

// In-place block-32 UE8M0 FP8 activation quantization (`floor = 1e-4`).
// Grid: `(n / 32, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_act_quant_fp8_ue8m0(float* x, unsigned int n) {
    unsigned int g = blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int idx = g * 32u + lane;
    if (idx >= n) return;
    float v = x[idx];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float scale = ds_ue8m0_ceil_f32(fmaxf(amax, 1e-4f) / 448.0f);
    x[idx] = ds_quant_e4m3_f32(v / scale) * scale;
}

// Quantizes ONLY active local routed expert slots `[slot * inter .. (slot + 1) * inter]` in-place.
// Grid: `(inter / 32, top_k, batch)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_act_quant_fp8_ue8m0_routed(
    float* moe_act,
    const unsigned int* chosen_ids,
    unsigned int inter,
    unsigned int expert_offset,
    unsigned int local_experts
) {
    unsigned int slot_g = blockIdx.z * gridDim.y + blockIdx.y;
    unsigned int ei = chosen_ids[slot_g];
    if (ei < expert_offset || ei >= expert_offset + local_experts) return;
    size_t idx = (size_t)slot_g * inter + blockIdx.x * 32u + threadIdx.x;
    float v = moe_act[idx];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float scale = ds_ue8m0_ceil_f32(fmaxf(amax, 1e-4f) / 448.0f);
    moe_act[idx] = ds_quant_e4m3_f32(v / scale) * scale;
}

// In-place block-32 UE8M0 FP4 activation quantization (`floor = 6 * 2^-126`).
// Grid: `(n / 32, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_act_quant_fp4_ue8m0(float* x, unsigned int n) {
    unsigned int g = blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int idx = g * 32u + lane;
    if (idx >= n) return;
    float v = x[idx];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float floor_val = ldexpf(6.0f, -126);
    float scale = ds_ue8m0_ceil_f32(fmaxf(amax, floor_val) / 6.0f);
    x[idx] = ds_quant_e2m1_f32(v / scale) * scale;
}

// In-place block-16 E4M3 FP4 activation quantization (`floor = 6 * 2^-9`).
// Grid: `(n / 16, 1, 1)`, Block: `(16, 1, 1)`.
extern "C" __global__ void ds_act_quant_fp4_e4m3(float* x, unsigned int n) {
    unsigned int g = blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int idx = g * 16u + lane;
    if (idx >= n) return;
    float v = x[idx];
    float amax = fabsf(v);
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0x0000ffffu, amax, off));
    }
    const float floor_val = ldexpf(6.0f, -9);
    float scale = ds_quant_e4m3_f32(fmaxf(amax, floor_val) / 6.0f);
    x[idx] = ds_quant_e2m1_f32(v / scale) * scale;
}

// Out-of-place block-32 UE8M0 FP4 activation quantization directly into lossless BF16 (`E2M1 * 2^e`
// has at most 2 mantissa bits, so BF16's 7 mantissa bits and identical 8-bit exponent are bit-exact).
// Grid: `(n / 32, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_act_quant_fp4_ue8m0_bf16(
    const float* __restrict__ x,
    unsigned short* __restrict__ out_bf16,
    unsigned int n
) {
    unsigned int g = blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int idx = g * 32u + lane;
    if (idx >= n) return;
    float v = __ldg(&x[idx]);
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float floor_val = ldexpf(6.0f, -126);
    float scale = ds_ue8m0_ceil_f32(fmaxf(amax, floor_val) / 6.0f);
    float q = ds_quant_e2m1_f32(v / scale) * scale;
    out_bf16[idx] = (unsigned short)(__float_as_uint(q) >> 16);
}

// Out-of-place block-16 E4M3 FP4 activation quantization directly into lossless BF16 (`E2M1 * E4M3`
// has at most 5 mantissa bits <= BF16's 7 mantissa bits and lies well inside BF16 normal range).
// Grid: `(n / 16, 1, 1)`, Block: `(16, 1, 1)`.
extern "C" __global__ void ds_act_quant_fp4_e4m3_bf16(
    const float* __restrict__ x,
    unsigned short* __restrict__ out_bf16,
    unsigned int n
) {
    unsigned int g = blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int idx = g * 16u + lane;
    if (idx >= n) return;
    float v = __ldg(&x[idx]);
    float amax = fabsf(v);
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0x0000ffffu, amax, off));
    }
    const float floor_val = ldexpf(6.0f, -9);
    float scale = ds_quant_e4m3_f32(fmaxf(amax, floor_val) / 6.0f);
    float q = ds_quant_e2m1_f32(v / scale) * scale;
    out_bf16[idx] = (unsigned short)(__float_as_uint(q) >> 16);
}

// Exact E2M1 round-to-nearest-even f32 -> 4-bit code (matches `ds_quant_e2m1_f32` / `dluth_core::f32_to_e2m1`).
__device__ __forceinline__ unsigned int ds_f32_to_e2m1_u4(float x) {
    float ax = fabsf(x);
    unsigned int mag;
    if (ax <= 0.25f) {
        mag = 0u;
    } else if (ax < 0.75f) {
        mag = 1u;
    } else if (ax <= 1.25f) {
        mag = 2u;
    } else if (ax < 1.75f) {
        mag = 3u;
    } else if (ax <= 2.5f) {
        mag = 4u;
    } else if (ax < 3.5f) {
        mag = 5u;
    } else if (ax <= 5.0f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return mag | (signbit(x) ? 8u : 0u);
}

// Out-of-place block-32 UE8M0 FP4 quantization into lossless packed MXFP4 rows.
// Each row (`cols` divisible by 32) is stored in `row_stride` bytes: `[0..cols/2)` packed E2M1 nibbles
// (low nibble = even index, high nibble = odd index) followed by `[cols/2..cols/2+cols/32)` UE8M0 scales.
// Grid: `(rows * (cols / 32), 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_act_quant_fp4_ue8m0_pack_rows(
    const float* __restrict__ x,
    unsigned char* __restrict__ out_packed,
    unsigned int cols,
    unsigned int row_stride
) {
    unsigned int blocks_per_row = cols >> 5;
    unsigned int g = blockIdx.x;
    unsigned int row = g / blocks_per_row;
    unsigned int blk = g - row * blocks_per_row;
    unsigned int lane = threadIdx.x;
    float v = __ldg(&x[(size_t)row * cols + blk * 32u + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float floor_val = ldexpf(6.0f, -126);
    float scale = ds_ue8m0_ceil_f32(fmaxf(amax, floor_val) / 6.0f);
    unsigned int code = ds_f32_to_e2m1_u4(v / scale);
    unsigned int odd_code = __shfl_down_sync(0xffffffffu, code, 1);
    unsigned char* dst_row = out_packed + (size_t)row * row_stride;
    if ((lane & 1u) == 0u) {
        dst_row[blk * 16u + (lane >> 1)] = (unsigned char)(code | (odd_code << 4));
    }
    if (lane == 0u) {
        dst_row[(cols >> 1) + blk] = ds_f32_pow2_to_ue8m0(scale);
    }
}

// Out-of-place block-16 E4M3 FP4 quantization into lossless packed NVFP4 rows.
// Each row (`cols` divisible by 16) is stored in `row_stride` bytes: `[0..cols/2)` packed E2M1 nibbles
// followed by `[cols/2..cols/2+cols/16)` E4M3 scales (`288` bytes for `cols == 512`).
// Grid: `(rows * (cols / 16), 1, 1)`, Block: `(16, 1, 1)`.
extern "C" __global__ void ds_act_quant_fp4_e4m3_pack_rows(
    const float* __restrict__ x,
    unsigned char* __restrict__ out_packed,
    unsigned int cols,
    unsigned int row_stride
) {
    unsigned int blocks_per_row = cols >> 4;
    unsigned int g = blockIdx.x;
    unsigned int row = g / blocks_per_row;
    unsigned int blk = g - row * blocks_per_row;
    unsigned int lane = threadIdx.x;
    float v = __ldg(&x[(size_t)row * cols + blk * 16u + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0x0000ffffu, amax, off));
    }
    const float floor_val = ldexpf(6.0f, -9);
    unsigned char sc_u8 = ds_f32_to_e4m3_u8(fminf(fmaxf(amax, floor_val) / 6.0f, 448.0f));
    float scale = ds_decode_e4m3x2(sc_u8, 0u).x;
    unsigned int code = ds_f32_to_e2m1_u4(v / scale);
    unsigned int odd_code = __shfl_down_sync(0x0000ffffu, code, 1);
    unsigned char* dst_row = out_packed + (size_t)row * row_stride;
    if ((lane & 1u) == 0u) {
        dst_row[blk * 8u + (lane >> 1)] = (unsigned char)(code | (odd_code << 4));
    }
    if (lane == 0u) {
        dst_row[(cols >> 1) + blk] = sc_u8;
    }
}

// Decode one 16-element NVFP4-E4M3 block (`blk` in `0..31` for `D == 512`) from a packed `288`-byte
// row (`256B` codes + `32B` scales) directly into 16 BF16 elements (bit-exact).
__device__ __forceinline__ void ds_decode_nvfp4_e4m3_to_bf16x16(
    const unsigned char* __restrict__ row_ptr,
    unsigned int blk,
    unsigned short* __restrict__ dst_bf16
) {
    uint2 c = __ldg(reinterpret_cast<const uint2*>(row_ptr) + blk);
    unsigned char sc_u8 = __ldg(row_ptr + 256u + blk);
    float sc = ds_decode_e4m3x2(sc_u8, 0u).x;
    float2 p0, p1, p2, p3, p4, p5, p6, p7;
    ds_decode_e2m1x8(c.x, p0, p1, p2, p3);
    ds_decode_e2m1x8(c.y, p4, p5, p6, p7);
    auto pack2 = [sc](float2 p) -> unsigned int {
        unsigned int a = __float_as_uint(p.x * sc) >> 16;
        unsigned int b = __float_as_uint(p.y * sc) & 0xffff0000u;
        return a | b;
    };
    *reinterpret_cast<uint4*>(dst_bf16 + blk * 16u)      = make_uint4(pack2(p0), pack2(p1), pack2(p2), pack2(p3));
    *reinterpret_cast<uint4*>(dst_bf16 + blk * 16u + 8u) = make_uint4(pack2(p4), pack2(p5), pack2(p6), pack2(p7));
}

// Vectorized 4-warp MXFP4 GEMV (`codes: [rows, cols/2]`, `scales: [rows, cols/32]`, `x_q: [cols]`).
// Grid: `((rows + 3) / 4, 1, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_mxfp4_matvec(
    const unsigned char* codes,
    const unsigned char* scales,
    const float* x_q,
    float* out,
    unsigned int rows,
    unsigned int cols,
    unsigned int accumulate
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    unsigned int lane = threadIdx.x;
    unsigned int blocks = cols >> 5;
    const uint4* row_codes = reinterpret_cast<const uint4*>(codes + (size_t)row * (cols >> 1));
    const unsigned char* row_scales = scales + (size_t)row * blocks;
    const float4* x4 = reinterpret_cast<const float4*>(x_q);

    float acc = 0.0f;
    for (unsigned int b = lane; b < blocks; b += 32u) {
        float w_scale = ds_e8m0_to_f32(__ldg(&row_scales[b]));
        uint4 cw = __ldg(&row_codes[b]);
        acc = fmaf(ds_dot_mxfp4_block32(cw, x4 + (b << 3)), w_scale, acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        if (accumulate) out[row] += acc;
        else out[row] = acc;
    }
}

// Fused device-driven MXFP4 routed MoE `gate + up + clamped SwiGLU * weight`.
// Reads `x_q` ONCE per 32-element block for both `w1` (gate) and `w3` (up).
// Grid: `((inter + 3) / 4, top_k, batch)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_mxfp4_gate_up_silu_routed(
    const uint64_t* w1_codes_ptrs,
    const uint64_t* w1_scales_ptrs,
    const uint64_t* w3_codes_ptrs,
    const uint64_t* w3_scales_ptrs,
    const float* x_q,
    const unsigned int* chosen_ids,
    const float* chosen_weights,
    float* moe_act,
    unsigned int inter,
    unsigned int hidden,
    unsigned int expert_offset,
    unsigned int local_experts,
    float limit
) {
    unsigned int tok = blockIdx.z;
    unsigned int slot_g = tok * gridDim.y + blockIdx.y;
    unsigned int ei = chosen_ids[slot_g];
    if (ei < expert_offset || ei >= expert_offset + local_experts) return;
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= inter) return;
    unsigned int local_e = ei - expert_offset;
    unsigned int lane = threadIdx.x;
    unsigned int blocks = hidden >> 5;
    size_t code_row_off = (size_t)row * (hidden >> 1);
    size_t scale_row_off = (size_t)row * blocks;

    const uint4* w1c = reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned char*>(w1_codes_ptrs[local_e]) + code_row_off);
    const unsigned char* w1s = reinterpret_cast<const unsigned char*>(w1_scales_ptrs[local_e]) + scale_row_off;
    const uint4* w3c = reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned char*>(w3_codes_ptrs[local_e]) + code_row_off);
    const unsigned char* w3s = reinterpret_cast<const unsigned char*>(w3_scales_ptrs[local_e]) + scale_row_off;
    const float4* x4 = reinterpret_cast<const float4*>(x_q + (size_t)tok * hidden);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (unsigned int b = lane; b < blocks; b += 32u) {
        const float4* xb = x4 + (b << 3);
        float s1 = ds_e8m0_to_f32(__ldg(&w1s[b]));
        float s3 = ds_e8m0_to_f32(__ldg(&w3s[b]));
        uint4 c1 = __ldg(&w1c[b]);
        uint4 c3 = __ldg(&w3c[b]);
        acc_g = fmaf(ds_dot_mxfp4_block32(c1, xb), s1, acc_g);
        acc_u = fmaf(ds_dot_mxfp4_block32(c3, xb), s3, acc_u);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
    }
    if (lane == 0) {
        float g = fminf(acc_g, limit);
        float u = fmaxf(-limit, fminf(acc_u, limit));
        float silu = g / (1.0f + expf(-g));
        moe_act[(size_t)slot_g * inter + row] = silu * u * chosen_weights[slot_g];
    }
}

// Fused device-driven MXFP4 routed MoE down-projection summing all active local experts
// in strict ascending slot order (zero atomics, zero separate zeroing kernel).
// Grid: `((hidden + 3) / 4, batch, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_mxfp4_down_routed(
    const uint64_t* w2_codes_ptrs,
    const uint64_t* w2_scales_ptrs,
    const float* moe_act,
    const unsigned int* chosen_ids,
    float* moe_out,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k,
    unsigned int expert_offset,
    unsigned int local_experts
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= hidden) return;
    unsigned int tok = blockIdx.y;
    chosen_ids += (size_t)tok * top_k;
    moe_act += (size_t)tok * top_k * inter;
    moe_out += (size_t)tok * hidden;
    unsigned int lane = threadIdx.x;
    unsigned int blocks = inter >> 5;
    size_t code_row_off = (size_t)row * (inter >> 1);
    size_t scale_row_off = (size_t)row * blocks;

    float total = 0.0f;
    for (unsigned int slot = 0; slot < top_k; ++slot) {
        unsigned int ei = chosen_ids[slot];
        if (ei < expert_offset || ei >= expert_offset + local_experts) continue;
        unsigned int local_e = ei - expert_offset;
        const uint4* w2c = reinterpret_cast<const uint4*>(
            reinterpret_cast<const unsigned char*>(w2_codes_ptrs[local_e]) + code_row_off);
        const unsigned char* w2s = reinterpret_cast<const unsigned char*>(w2_scales_ptrs[local_e]) + scale_row_off;
        const float4* x4 = reinterpret_cast<const float4*>(moe_act + (size_t)slot * inter);
        float acc = 0.0f;
        for (unsigned int b = lane; b < blocks; b += 32u) {
            float ws = ds_e8m0_to_f32(__ldg(&w2s[b]));
            uint4 cw = __ldg(&w2c[b]);
            acc = fmaf(ds_dot_mxfp4_block32(cw, x4 + (b << 3)), ws, acc);
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) total += acc;
    }
    if (lane == 0) {
        moe_out[row] = total;
    }
}

// Vectorized 4-warp 2D [32, 32] FP8 + UE8M0 GEMV (`values: [rows, cols]`, `scales: [rows/32, cols/32]`).
// Grid: `((rows + 3) / 4, 1, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_fp8_block2d_matvec(
    const unsigned char* values,
    const unsigned char* scales,
    const float* x_q,
    float* out,
    unsigned int rows,
    unsigned int cols,
    unsigned int accumulate
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    unsigned int lane = threadIdx.x;
    unsigned int col_blocks = cols >> 5;
    unsigned int row_block = row >> 5;
    const uint4* row_vals = reinterpret_cast<const uint4*>(values + (size_t)row * cols);
    const unsigned char* row_scales = scales + (size_t)row_block * col_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(x_q);

    float acc = 0.0f;
    for (unsigned int b = lane; b < col_blocks; b += 32u) {
        float w_scale = ds_e8m0_to_f32(__ldg(&row_scales[b]));
        uint4 v0 = __ldg(&row_vals[b << 1]);
        uint4 v1 = __ldg(&row_vals[(b << 1) + 1]);
        acc = fmaf(ds_dot_fp8_block32(v0, v1, x4 + (b << 3)), w_scale, acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        if (accumulate) out[row] += acc;
        else out[row] = acc;
    }
}

// Fused 2D FP8 shared-expert `w1 + w3 + clamped SwiGLU` (reads `x_q` ONCE!).
// Grid: `((inter + 3) / 4, 1, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_fp8_gate_up_silu(
    const unsigned char* w1_vals,
    const unsigned char* w1_scales,
    const unsigned char* w3_vals,
    const unsigned char* w3_scales,
    const float* x_q,
    float* out,
    unsigned int inter,
    unsigned int hidden,
    float limit
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= inter) return;
    unsigned int lane = threadIdx.x;
    unsigned int col_blocks = hidden >> 5;
    unsigned int row_block = row >> 5;
    const uint4* r1v = reinterpret_cast<const uint4*>(w1_vals + (size_t)row * hidden);
    const unsigned char* r1s = w1_scales + (size_t)row_block * col_blocks;
    const uint4* r3v = reinterpret_cast<const uint4*>(w3_vals + (size_t)row * hidden);
    const unsigned char* r3s = w3_scales + (size_t)row_block * col_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(x_q);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (unsigned int b = lane; b < col_blocks; b += 32u) {
        const float4* xb = x4 + (b << 3);
        float s1 = ds_e8m0_to_f32(__ldg(&r1s[b]));
        float s3 = ds_e8m0_to_f32(__ldg(&r3s[b]));
        uint4 a0 = __ldg(&r1v[b << 1]);
        uint4 a1 = __ldg(&r1v[(b << 1) + 1]);
        uint4 b0 = __ldg(&r3v[b << 1]);
        uint4 b1 = __ldg(&r3v[(b << 1) + 1]);
        acc_g = fmaf(ds_dot_fp8_block32(a0, a1, xb), s1, acc_g);
        acc_u = fmaf(ds_dot_fp8_block32(b0, b1, xb), s3, acc_u);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
    }
    if (lane == 0) {
        float g = fminf(acc_g, limit);
        float u = fmaxf(-limit, fminf(acc_u, limit));
        float silu = g / (1.0f + expf(-g));
        out[row] = silu * u;
    }
}

// Vectorized 4-warp BF16 GEMV (`weight: [rows, cols]` as u16 BF16, `cols % 8 == 0`, `x: [cols]`).
// Grid: `((rows + 3) / 4, 1, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_bf16_matvec(
    const unsigned short* weight,
    const float* x,
    float* out,
    unsigned int rows,
    unsigned int cols,
    unsigned int accumulate
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    unsigned int lane = threadIdx.x;
    float acc = 0.0f;
    if ((cols & 7u) == 0u) {
        unsigned int chunks = cols >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(weight + (size_t)row * cols);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (unsigned int c = lane; c < chunks; c += 32u) {
            uint4 wv = __ldg(&w4[c]);
            float4 xa = __ldg(&x4[c << 1]);
            float4 xb = __ldg(&x4[(c << 1) + 1]);
            acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc);
            acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
            acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
            acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
            acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
        }
    } else {
        const unsigned short* wrow = weight + (size_t)row * cols;
        for (unsigned int c = lane; c < cols; c += 32u) {
            acc = fmaf(ds_bf16_to_f32(__ldg(&wrow[c])), __ldg(&x[c]), acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        if (accumulate) out[row] += acc;
        else out[row] = acc;
    }
}

// Device-driven BF16 routed MoE `gate + up + clamped SwiGLU * weight`.
// Grid: `((inter + 3) / 4, top_k, batch)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_bf16_gate_up_silu_routed(
    const uint64_t* w1_ptrs,
    const uint64_t* w3_ptrs,
    const float* x,
    const unsigned int* chosen_ids,
    const float* chosen_weights,
    float* moe_act,
    unsigned int inter,
    unsigned int hidden,
    unsigned int expert_offset,
    unsigned int local_experts,
    float limit
) {
    unsigned int tok = blockIdx.z;
    unsigned int slot_g = tok * gridDim.y + blockIdx.y;
    unsigned int ei = chosen_ids[slot_g];
    if (ei < expert_offset || ei >= expert_offset + local_experts) return;
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= inter) return;
    unsigned int local_e = ei - expert_offset;
    unsigned int lane = threadIdx.x;
    unsigned int chunks = hidden >> 3;
    const uint4* w1 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned short*>(w1_ptrs[local_e]) + (size_t)row * hidden);
    const uint4* w3 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned short*>(w3_ptrs[local_e]) + (size_t)row * hidden);
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)tok * hidden);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (unsigned int c = lane; c < chunks; c += 32u) {
        uint4 a = __ldg(&w1[c]);
        uint4 b = __ldg(&w3[c]);
        float4 xa = __ldg(&x4[c << 1]);
        float4 xb = __ldg(&x4[(c << 1) + 1]);
        acc_g = fmaf(__uint_as_float(a.x << 16), xa.x, acc_g);
        acc_g = fmaf(__uint_as_float(a.x & 0xffff0000u), xa.y, acc_g);
        acc_g = fmaf(__uint_as_float(a.y << 16), xa.z, acc_g);
        acc_g = fmaf(__uint_as_float(a.y & 0xffff0000u), xa.w, acc_g);
        acc_g = fmaf(__uint_as_float(a.z << 16), xb.x, acc_g);
        acc_g = fmaf(__uint_as_float(a.z & 0xffff0000u), xb.y, acc_g);
        acc_g = fmaf(__uint_as_float(a.w << 16), xb.z, acc_g);
        acc_g = fmaf(__uint_as_float(a.w & 0xffff0000u), xb.w, acc_g);

        acc_u = fmaf(__uint_as_float(b.x << 16), xa.x, acc_u);
        acc_u = fmaf(__uint_as_float(b.x & 0xffff0000u), xa.y, acc_u);
        acc_u = fmaf(__uint_as_float(b.y << 16), xa.z, acc_u);
        acc_u = fmaf(__uint_as_float(b.y & 0xffff0000u), xa.w, acc_u);
        acc_u = fmaf(__uint_as_float(b.z << 16), xb.x, acc_u);
        acc_u = fmaf(__uint_as_float(b.z & 0xffff0000u), xb.y, acc_u);
        acc_u = fmaf(__uint_as_float(b.w << 16), xb.z, acc_u);
        acc_u = fmaf(__uint_as_float(b.w & 0xffff0000u), xb.w, acc_u);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
    }
    if (lane == 0) {
        float g = fminf(acc_g, limit);
        float u = fmaxf(-limit, fminf(acc_u, limit));
        float silu = g / (1.0f + expf(-g));
        moe_act[(size_t)slot_g * inter + row] = silu * u * chosen_weights[slot_g];
    }
}

// Device-driven BF16 routed MoE down-projection summing active local experts deterministically.
// Grid: `((hidden + 3) / 4, batch, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_bf16_down_routed(
    const uint64_t* w2_ptrs,
    const float* moe_act,
    const unsigned int* chosen_ids,
    float* moe_out,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k,
    unsigned int expert_offset,
    unsigned int local_experts
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= hidden) return;
    unsigned int tok = blockIdx.y;
    chosen_ids += (size_t)tok * top_k;
    moe_act += (size_t)tok * top_k * inter;
    moe_out += (size_t)tok * hidden;
    unsigned int lane = threadIdx.x;
    unsigned int chunks = inter >> 3;
    float total = 0.0f;
    for (unsigned int slot = 0; slot < top_k; ++slot) {
        unsigned int ei = chosen_ids[slot];
        if (ei < expert_offset || ei >= expert_offset + local_experts) continue;
        unsigned int local_e = ei - expert_offset;
        const uint4* w2 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const unsigned short*>(w2_ptrs[local_e]) + (size_t)row * inter);
        const float4* x4 = reinterpret_cast<const float4*>(moe_act + (size_t)slot * inter);
        float acc = 0.0f;
        for (unsigned int c = lane; c < chunks; c += 32u) {
            uint4 wv = __ldg(&w2[c]);
            float4 xa = __ldg(&x4[c << 1]);
            float4 xb = __ldg(&x4[(c << 1) + 1]);
            acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc);
            acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
            acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
            acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
            acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) total += acc;
    }
    if (lane == 0) moe_out[row] = total;
}

// FP32 RMSNorm (supports `batch` tokens via `grid = (batch, 1, 1)`).
// Grid: `(batch, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_rmsnorm(
    const float* x,
    const float* weight,
    float* out,
    unsigned int n,
    float eps
) {
    __shared__ float warp_sum[8];
    unsigned int tok = blockIdx.x;
    x += (size_t)tok * n;
    out += (size_t)tok * n;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    float local = 0.0f;
    for (unsigned int i = tid; i < n; i += 256u) {
        float v = x[i];
        local = fmaf(v, v, local);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_xor_sync(0xffffffffu, local, off);
    }
    if (lane == 0) warp_sum[warp] = local;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (unsigned int w = 0; w < 8u; ++w) total += warp_sum[w];
        warp_sum[0] = rsqrtf(total / (float)n + eps);
    }
    __syncthreads();
    float inv = warp_sum[0];
    for (unsigned int i = tid; i < n; i += 256u) {
        out[i] = x[i] * inv * weight[i];
    }
}

// Clamped SwiGLU multiplied by `scale`.
// Grid: `((n + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_silu_mul_clamped_scale(
    const float* gate,
    const float* up,
    float* out,
    unsigned int n,
    float limit,
    float scale
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = fminf(gate[i], limit);
    float u = fmaxf(-limit, fminf(up[i], limit));
    float silu = g / (1.0f + expf(-g));
    out[i] = silu * u * scale;
}

// Phase 1 of batched mHC mixing: projects `hc_fn[mix_hc, hc_mult * hidden]` ONCE across up to 8 tokens
// per pass (`grid = (mix_hc + 1, 1, 1)`, `block = (256, 1, 1)`). Block `mix_hc` computes per-token
// `rstd` over `streams` concurrently so `ds_hc_mixes_sinkhorn` never re-reads `streams`.
extern "C" __global__ void ds_hc_mixes_proj(
    const float* __restrict__ streams,
    const float* __restrict__ hc_fn,
    float* __restrict__ out_mixes,
    float* __restrict__ out_rstd,
    unsigned int hc_mult,
    unsigned int hidden,
    unsigned int batch,
    float norm_eps
) {
    __shared__ float warp_sum[8][8];
    unsigned int m = blockIdx.x;
    unsigned int mix_hc = (2u + hc_mult) * hc_mult;
    if (m > mix_hc) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int hc_dim = hc_mult * hidden;
    unsigned int hc_dim4 = hc_dim >> 2;
    const float4* w4 = (m < mix_hc) ? reinterpret_cast<const float4*>(hc_fn + (size_t)m * hc_dim) : nullptr;

    for (unsigned int base = 0u; base < batch; base += 8u) {
        unsigned int sub = (batch - base < 8u) ? (batch - base) : 8u;
        float acc[8];
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; ++t) acc[t] = 0.0f;

        if (m < mix_hc) {
            for (unsigned int i = tid; i < hc_dim4; i += 256u) {
                float4 wv = __ldg(&w4[i]);
                #pragma unroll
                for (unsigned int t = 0u; t < 8u; ++t) {
                    if (t < sub) {
                        const float4* s4 = reinterpret_cast<const float4*>(streams + (size_t)(base + t) * hc_dim);
                        float4 sv = __ldg(&s4[i]);
                        acc[t] = fmaf(sv.x, wv.x, acc[t]);
                        acc[t] = fmaf(sv.y, wv.y, acc[t]);
                        acc[t] = fmaf(sv.z, wv.z, acc[t]);
                        acc[t] = fmaf(sv.w, wv.w, acc[t]);
                    }
                }
            }
        } else {
            for (unsigned int i = tid; i < hc_dim4; i += 256u) {
                #pragma unroll
                for (unsigned int t = 0u; t < 8u; ++t) {
                    if (t < sub) {
                        const float4* s4 = reinterpret_cast<const float4*>(streams + (size_t)(base + t) * hc_dim);
                        float4 sv = __ldg(&s4[i]);
                        acc[t] = fmaf(sv.x, sv.x, acc[t]);
                        acc[t] = fmaf(sv.y, sv.y, acc[t]);
                        acc[t] = fmaf(sv.z, sv.z, acc[t]);
                        acc[t] = fmaf(sv.w, sv.w, acc[t]);
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; ++t) {
            if (t < sub) {
                float a = acc[t];
                for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
                if (lane == 0u) warp_sum[warp][t] = a;
            }
        }
        __syncthreads();
        if (tid < sub) {
            float tot = 0.0f;
            for (unsigned int w = 0u; w < 8u; ++w) tot += warp_sum[w][tid];
            if (m < mix_hc) {
                out_mixes[(size_t)(base + tid) * mix_hc + m] = tot;
            } else {
                out_rstd[base + tid] = rsqrtf(tot / (float)hc_dim + norm_eps);
            }
        }
        if (base + 8u < batch) __syncthreads();
    }
}

// Phase 2 of batched mHC mixing: scales `mixes_raw` by precomputed `hc_rstd[tok]` and runs exact
// FP32 `split_sinkhorn` (zero `streams` reads). Grid: `(1, 1, 1)`, Block: `(batch, 1, 1)`.
extern "C" __global__ void ds_hc_mixes_sinkhorn(
    const float* __restrict__ hc_rstd,
    const float* __restrict__ mixes_raw,
    const float* __restrict__ hc_base,
    float scale0,
    float scale1,
    float scale2,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    unsigned int hc_mult,
    unsigned int sinkhorn_iters,
    float hc_eps
) {
    unsigned int tok = threadIdx.x;
    unsigned int mix_hc = (2u + hc_mult) * hc_mult;
    mixes_raw += (size_t)tok * mix_hc;
    out_pre += (size_t)tok * hc_mult;
    out_post += (size_t)tok * hc_mult;
    out_comb += (size_t)tok * hc_mult * hc_mult;

    float rstd = hc_rstd[tok];
    for (unsigned int j = 0u; j < hc_mult; ++j) {
        float x = mixes_raw[j] * rstd * scale0 + hc_base[j];
        out_pre[j] = 1.0f / (1.0f + expf(-x)) + hc_eps;
    }
    for (unsigned int j = 0u; j < hc_mult; ++j) {
        float x = mixes_raw[j + hc_mult] * rstd * scale1 + hc_base[j + hc_mult];
        out_post[j] = 2.0f / (1.0f + expf(-x));
    }
    float comb[64];
    for (unsigned int j = 0u; j < hc_mult; ++j) {
        float max_v = -3.402823466e+38f;
        for (unsigned int k = 0u; k < hc_mult; ++k) {
            unsigned int idx = j * hc_mult + k + 2u * hc_mult;
            float v = mixes_raw[idx] * rstd * scale2 + hc_base[idx];
            comb[j * hc_mult + k] = v;
            if (v > max_v) max_v = v;
        }
        float sum = 0.0f;
        for (unsigned int k = 0u; k < hc_mult; ++k) {
            float e = expf(comb[j * hc_mult + k] - max_v);
            comb[j * hc_mult + k] = e;
            sum += e;
        }
        for (unsigned int k = 0u; k < hc_mult; ++k) {
            comb[j * hc_mult + k] = comb[j * hc_mult + k] / sum + hc_eps;
        }
    }
    for (unsigned int it = 0u; it < sinkhorn_iters; ++it) {
        if (it > 0u) {
            for (unsigned int j = 0u; j < hc_mult; ++j) {
                float sum = 0.0f;
                for (unsigned int k = 0u; k < hc_mult; ++k) sum += comb[j * hc_mult + k];
                float inv = 1.0f / (sum + hc_eps);
                for (unsigned int k = 0u; k < hc_mult; ++k) comb[j * hc_mult + k] *= inv;
            }
        }
        for (unsigned int k = 0u; k < hc_mult; ++k) {
            float sum = 0.0f;
            for (unsigned int j = 0u; j < hc_mult; ++j) sum += comb[j * hc_mult + k];
            float inv = 1.0f / (sum + hc_eps);
            for (unsigned int j = 0u; j < hc_mult; ++j) comb[j * hc_mult + k] *= inv;
        }
    }
    for (unsigned int i = 0u; i < hc_mult * hc_mult; ++i) out_comb[i] = comb[i];
}

// GPU-resident lagged mHC mixing (`hc_mixes` + `split_sinkhorn`), zero host round-trips.
// Supports `hc_mult <= 8` (`mix_hc <= 80`) and `batch` tokens via `grid = (batch, 1, 1)`.
// Grid: `(batch, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_hc_mixes(
    const float* streams,
    const float* hc_fn,
    const float* hc_base,
    float scale0,
    float scale1,
    float scale2,
    float* out_pre,
    float* out_post,
    float* out_comb,
    unsigned int hc_mult,
    unsigned int hidden,
    float norm_eps,
    unsigned int sinkhorn_iters,
    float hc_eps
) {
    __shared__ float warp_sum[8];
    __shared__ float mixes[80];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int hc_dim = hc_mult * hidden;
    unsigned int mix_hc = (2u + hc_mult) * hc_mult;
    unsigned int tok = blockIdx.x;
    streams += (size_t)tok * hc_dim;
    out_pre += (size_t)tok * hc_mult;
    out_post += (size_t)tok * hc_mult;
    out_comb += (size_t)tok * hc_mult * hc_mult;

    // 1. Flattened RMS over `[hc_mult * hidden]`.
    float sq = 0.0f;
    for (unsigned int i = tid; i < hc_dim; i += 256u) {
        float v = __ldg(&streams[i]);
        sq = fmaf(v, v, sq);
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) warp_sum[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (unsigned int w = 0; w < 8u; ++w) t += warp_sum[w];
        warp_sum[0] = rsqrtf(t / (float)hc_dim + norm_eps);
    }
    __syncthreads();
    float rstd = warp_sum[0];

    // 2. Project `mix_hc` rows (`8` warps handle `mix_hc` rows in parallel via `float4`).
    unsigned int hc_dim4 = hc_dim >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(streams);
    for (unsigned int m = warp; m < mix_hc; m += 8u) {
        const float4* w4 = reinterpret_cast<const float4*>(hc_fn + (size_t)m * hc_dim);
        float dot = 0.0f;
        for (unsigned int i = lane; i < hc_dim4; i += 32u) {
            float4 sv = __ldg(&s4[i]);
            float4 wv = __ldg(&w4[i]);
            dot = fmaf(sv.x, wv.x, dot);
            dot = fmaf(sv.y, wv.y, dot);
            dot = fmaf(sv.z, wv.z, dot);
            dot = fmaf(sv.w, wv.w, dot);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if (lane == 0) mixes[m] = dot * rstd;
    }
    __syncthreads();

    // 3. Exact FP32 `split_sinkhorn` (thread 0 on tiny 4x4 matrix).
    if (tid == 0) {
        for (unsigned int j = 0; j < hc_mult; ++j) {
            float x = mixes[j] * scale0 + hc_base[j];
            out_pre[j] = 1.0f / (1.0f + expf(-x)) + hc_eps;
        }
        for (unsigned int j = 0; j < hc_mult; ++j) {
            float x = mixes[j + hc_mult] * scale1 + hc_base[j + hc_mult];
            out_post[j] = 2.0f / (1.0f + expf(-x));
        }
        float comb[64];
        for (unsigned int j = 0; j < hc_mult; ++j) {
            float max_v = -3.402823466e+38f;
            for (unsigned int k = 0; k < hc_mult; ++k) {
                unsigned int idx = j * hc_mult + k + 2u * hc_mult;
                float v = mixes[idx] * scale2 + hc_base[idx];
                comb[j * hc_mult + k] = v;
                if (v > max_v) max_v = v;
            }
            float sum = 0.0f;
            for (unsigned int k = 0; k < hc_mult; ++k) {
                float e = expf(comb[j * hc_mult + k] - max_v);
                comb[j * hc_mult + k] = e;
                sum += e;
            }
            for (unsigned int k = 0; k < hc_mult; ++k) {
                comb[j * hc_mult + k] = comb[j * hc_mult + k] / sum + hc_eps;
            }
        }
        // Column norm (iter 0), then (sinkhorn_iters - 1) row+col norms.
        for (unsigned int it = 0; it < sinkhorn_iters; ++it) {
            if (it > 0) {
                for (unsigned int j = 0; j < hc_mult; ++j) {
                    float sum = 0.0f;
                    for (unsigned int k = 0; k < hc_mult; ++k) sum += comb[j * hc_mult + k];
                    float inv = 1.0f / (sum + hc_eps);
                    for (unsigned int k = 0; k < hc_mult; ++k) comb[j * hc_mult + k] *= inv;
                }
            }
            for (unsigned int k = 0; k < hc_mult; ++k) {
                float sum = 0.0f;
                for (unsigned int j = 0; j < hc_mult; ++j) sum += comb[j * hc_mult + k];
                float inv = 1.0f / (sum + hc_eps);
                for (unsigned int j = 0; j < hc_mult; ++j) comb[j * hc_mult + k] *= inv;
            }
        }
        for (unsigned int i = 0; i < hc_mult * hc_mult; ++i) out_comb[i] = comb[i];
    }
}

// GPU-resident DeepSeek-V4.1 top-k router (`scoring_func`: 0=SqrtSoftplus, 1=Sigmoid, 2=Softmax).
// Exact lower-index tie-breaking, ascending expert output order, renorm (+ 1e-20), route_scale.
// Grid: `(batch, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_router_choose(
    const float* logits,
    const float* bias,
    unsigned int* out_ids,
    float* out_weights,
    unsigned int n_experts,
    unsigned int top_k,
    unsigned int scoring_func,
    unsigned int norm_topk_prob,
    float route_scale
) {
    __shared__ float scores[1024];
    __shared__ float sel[1024];
    __shared__ unsigned int picked_id[64];
    __shared__ float picked_w[64];
    __shared__ float warp_val[8];
    __shared__ unsigned int warp_idx[8];
    unsigned int tok = blockIdx.x;
    logits += (size_t)tok * n_experts;
    out_ids += (size_t)tok * top_k;
    out_weights += (size_t)tok * top_k;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;

    if (scoring_func == 2u) {
        // Softmax: parallel max + exp + sum.
        float lm = -3.402823466e+38f;
        for (unsigned int i = tid; i < n_experts; i += 256u) lm = fmaxf(lm, logits[i]);
        for (int off = 16; off > 0; off >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, off));
        if (lane == 0) warp_val[warp] = lm;
        __syncthreads();
        if (tid == 0) {
            float m = warp_val[0];
            for (unsigned int w = 1; w < 8u; ++w) m = fmaxf(m, warp_val[w]);
            warp_val[0] = m;
        }
        __syncthreads();
        float max_l = warp_val[0];
        float ls = 0.0f;
        for (unsigned int i = tid; i < n_experts; i += 256u) {
            float e = expf(logits[i] - max_l);
            scores[i] = e;
            ls += e;
        }
        for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
        if (lane == 0) warp_val[warp] = ls;
        __syncthreads();
        if (tid == 0) {
            float t = 0.0f;
            for (unsigned int w = 0; w < 8u; ++w) t += warp_val[w];
            warp_val[0] = 1.0f / t;
        }
        __syncthreads();
        float inv_t = warp_val[0];
        for (unsigned int i = tid; i < n_experts; i += 256u) {
            scores[i] *= inv_t;
            sel[i] = scores[i];
        }
    } else {
        for (unsigned int i = tid; i < n_experts; i += 256u) {
            float x = logits[i];
            float sc;
            if (scoring_func == 0u) {
                float sp = (x > 20.0f) ? x : log1pf(expf(x));
                sc = sqrtf(sp);
            } else {
                sc = 1.0f / (1.0f + expf(-x));
            }
            scores[i] = sc;
            sel[i] = sc + bias[i];
        }
    }
    __syncthreads();

    // Iterative argmax for `top_k` (ties break to lower expert index).
    for (unsigned int s = 0; s < top_k; ++s) {
        float best_v = -3.402823466e+38f;
        unsigned int best_i = 0xffffffffu;
        for (unsigned int i = tid; i < n_experts; i += 256u) {
            float v = sel[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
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
        if (lane == 0) {
            warp_val[warp] = best_v;
            warp_idx[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float mv = warp_val[0];
            unsigned int mi = warp_idx[0];
            for (unsigned int w = 1; w < 8u; ++w) {
                float ov = warp_val[w];
                unsigned int oi = warp_idx[w];
                if (ov > mv || (ov == mv && oi < mi)) {
                    mv = ov;
                    mi = oi;
                }
            }
            picked_id[s] = mi;
            picked_w[s] = scores[mi];
            sel[mi] = -3.402823466e+38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        // Sort `picked_id` / `picked_w` in ascending expert index order (matches CPU oracle).
        for (unsigned int i = 1; i < top_k; ++i) {
            unsigned int kid = picked_id[i];
            float kw = picked_w[i];
            int j = (int)i - 1;
            while (j >= 0 && picked_id[j] > kid) {
                picked_id[j + 1] = picked_id[j];
                picked_w[j + 1] = picked_w[j];
                --j;
            }
            picked_id[j + 1] = kid;
            picked_w[j + 1] = kw;
        }
        float sum = 0.0f;
        for (unsigned int i = 0; i < top_k; ++i) sum += picked_w[i];
        for (unsigned int i = 0; i < top_k; ++i) {
            float w = picked_w[i];
            if (scoring_func == 0u) {
                if (norm_topk_prob && top_k > 1u) w = w / (sum + 1e-20f);
                w *= route_scale;
            } else if (scoring_func == 1u) {
                if (sum > 0.0f) w /= sum;
                w *= route_scale;
            } else {
                w /= sum;
            }
            out_ids[i] = picked_id[i];
            out_weights[i] = w;
        }
    }
}

// Forward (`inverse == 0`) or inverse (`inverse != 0`) interleaved trailing-`rope_dim` YaRN RoPE.
// Grid: `(n_heads, batch, 1)`, Block: `(rope_dim / 2, 1, 1)` (token `t` uses `pos + t`).
extern "C" __global__ void ds_rope_interleaved(
    float* x,
    const float* freqs,
    unsigned int n_heads,
    unsigned int head_dim,
    unsigned int rope_dim,
    unsigned int pos,
    unsigned int inverse
) {
    unsigned int h = blockIdx.x;
    unsigned int tok = blockIdx.y;
    unsigned int pair = threadIdx.x;
    unsigned int half = rope_dim >> 1;
    if (h >= n_heads || pair >= half) return;
    float angle = (float)(pos + tok) * freqs[pair];
    float s, c;
    sincosf(angle, &s, &c);
    if (inverse) s = -s;
    size_t base = ((size_t)tok * n_heads + h) * head_dim + (head_dim - rope_dim) + (pair << 1);
    float a = x[base];
    float b = x[base + 1];
    x[base] = a * c - b * s;
    x[base + 1] = a * s + b * c;
}

// Graph-capturable variant of `ds_rope_interleaved` that reads `pos0` from a 1-u32 device buffer.
extern "C" __global__ void ds_rope_interleaved_pos_ptr(
    float* x,
    const float* freqs,
    unsigned int n_heads,
    unsigned int head_dim,
    unsigned int rope_dim,
    const unsigned int* pos_ptr,
    unsigned int inverse
) {
    unsigned int h = blockIdx.x;
    unsigned int tok = blockIdx.y;
    unsigned int pair = threadIdx.x;
    unsigned int half = rope_dim >> 1;
    if (h >= n_heads || pair >= half) return;
    unsigned int pos = *pos_ptr;
    float angle = (float)(pos + tok) * freqs[pair];
    float s, c;
    sincosf(angle, &s, &c);
    if (inverse) s = -s;
    size_t base = ((size_t)tok * n_heads + h) * head_dim + (head_dim - rope_dim) + (pair << 1);
    float a = x[base];
    float b = x[base + 1];
    x[base] = a * c - b * s;
    x[base + 1] = a * s + b * c;
}

// Multi-stream mHC pre-collapse: `out[j] = sum_s pre[s] * streams[s * hidden + j]`.
// Grid: `((hidden + 255) / 256, batch, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_hc_pre(
    const float* streams,
    const float* pre,
    float* out,
    unsigned int hc_mult,
    unsigned int hidden
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hidden) return;
    unsigned int tok = blockIdx.y;
    streams += (size_t)tok * hc_mult * hidden;
    pre += (size_t)tok * hc_mult;
    out += (size_t)tok * hidden;
    float acc = 0.0f;
    for (unsigned int s = 0; s < hc_mult; ++s) {
        acc = fmaf(pre[s], streams[(size_t)s * hidden + j], acc);
    }
    out[j] = acc;
}

// Multi-stream mHC post-mix.
// Grid: `((hidden + 255) / 256, hc_mult, batch)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_hc_post(
    const float* sub_out,
    const float* streams,
    const float* post,
    const float* comb,
    float* next_streams,
    unsigned int hc_mult,
    unsigned int hidden
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dst = blockIdx.y;
    if (j >= hidden || dst >= hc_mult) return;
    unsigned int tok = blockIdx.z;
    sub_out += (size_t)tok * hidden;
    streams += (size_t)tok * hc_mult * hidden;
    post += (size_t)tok * hc_mult;
    comb += (size_t)tok * hc_mult * hc_mult;
    next_streams += (size_t)tok * hc_mult * hidden;
    float acc = post[dst] * sub_out[j];
    for (unsigned int src = 0; src < hc_mult; ++src) {
        acc = fmaf(comb[src * hc_mult + dst], streams[(size_t)src * hidden + j], acc);
    }
    next_streams[(size_t)dst * hidden + j] = acc;
}

// Fused BF16-input Hyper-Connections post-mix reading directly from `reduce_mapped_bf16`,
// eliminating the standalone `ds_bf16_to_f32_vec` pass after BF16 prefill AllReduce.
// Grid: `((hidden + 255) / 256, hc_mult, batch)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_hc_post_bf16(
    const unsigned short* __restrict__ sub_out_bf16,
    const float* __restrict__ streams,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    float* __restrict__ next_streams,
    unsigned int hc_mult,
    unsigned int hidden
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dst = blockIdx.y;
    if (j >= hidden || dst >= hc_mult) return;
    unsigned int tok = blockIdx.z;
    sub_out_bf16 += (size_t)tok * hidden;
    streams += (size_t)tok * hc_mult * hidden;
    post += (size_t)tok * hc_mult;
    comb += (size_t)tok * hc_mult * hc_mult;
    next_streams += (size_t)tok * hc_mult * hidden;
    float sub = __uint_as_float((unsigned int)__ldg(&sub_out_bf16[j]) << 16);
    float acc = post[dst] * sub;
    for (unsigned int src = 0; src < hc_mult; ++src) {
        acc = fmaf(comb[src * hc_mult + dst], streams[(size_t)src * hidden + j], acc);
    }
    next_streams[(size_t)dst * hidden + j] = acc;
}

// Order-preserving IEEE-754 float -> uint32 mapping (matches Rust `f32::total_cmp` on all non-NaN values).
__device__ __forceinline__ unsigned int ds_f32_to_ordered_u32(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ unsigned int ds_block_excl_scan_u32(
    unsigned int flag,
    unsigned int tid,
    unsigned int* warp_totals,
    unsigned int* out_total
) {
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int mask = __ballot_sync(0xffffffffu, flag != 0u);
    unsigned int lane_mask = (1u << lane) - 1u;
    unsigned int in_warp = __popc(mask & lane_mask);
    if (lane == 31u) warp_totals[warp] = in_warp + flag;
    __syncthreads();
    if (tid == 0) {
        unsigned int sum = 0u;
        for (unsigned int w = 0; w < 8u; ++w) {
            unsigned int c = warp_totals[w];
            warp_totals[w] = sum;
            sum += c;
        }
        *out_total = sum;
    }
    __syncthreads();
    return warp_totals[warp] + in_warp;
}

// Fills sliding-window ring indices `all_idxs[0..win_size]` directly on GPU (eliminates host upload).
// Grid: `((win_size + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_fill_window_idxs(
    int* all_idxs,
    unsigned int win_size,
    unsigned int pos
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= win_size) return;
    unsigned int oldest = (pos % win_size) + 1u;
    unsigned int slot = (oldest + j < win_size) ? (oldest + j) : (oldest + j - win_size);
    all_idxs[j] = (slot <= pos) ? (int)slot : -1;
}

// Batched causal sliding-window index fill for `batch` tokens starting at `pos0`.
// References untouched pre-batch `win_kv` slots `[0..win_size)` for `p < pos0` and current-batch
// `batch_kv` slots `[win_size .. win_size + batch)` for `p >= pos0`, so batched attention reads
// causally exact keys even when `pos0 + batch` wraps past `win_size` before `ds_kv_scatter_batch`.
// Grid: `((win_size + 255) / 256, batch, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_fill_window_idxs_batch(
    int* __restrict__ all_idxs,
    unsigned int stride,
    unsigned int win_size,
    unsigned int pos0
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= win_size) return;
    unsigned int tok = blockIdx.y;
    unsigned int pos_t = pos0 + tok;
    unsigned int valid_count = (pos_t + 1u < win_size) ? (pos_t + 1u) : win_size;
    unsigned int pad = win_size - valid_count;
    int code = -1;
    if (j >= pad) {
        unsigned int p = pos_t + 1u + j - win_size;
        code = (p < pos0) ? (int)(p % win_size) : (int)(win_size + (p - pos0));
    }
    all_idxs[(size_t)tok * stride + j] = code;
}

// Batched sliding-window KV scatter (+ optional pre-write rollback backup) for `batch <= win_size`.
// Grid: `(((head_dim / 4) + 127) / 128, batch, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_kv_scatter_batch(
    float* __restrict__ win_kv,
    const float* __restrict__ batch_kv,
    float* __restrict__ backup,
    unsigned int head_dim,
    unsigned int win_size,
    unsigned int pos0
) {
    unsigned int d4 = head_dim >> 2;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d4) return;
    unsigned int tok = blockIdx.y;
    unsigned int win_slot = (pos0 + tok) % win_size;
    float4* dst = reinterpret_cast<float4*>(win_kv + (size_t)win_slot * head_dim);
    const float4* src = reinterpret_cast<const float4*>(batch_kv + (size_t)tok * head_dim);
    if (backup != nullptr) {
        float4* bak = reinterpret_cast<float4*>(backup + (size_t)tok * head_dim);
        bak[i] = dst[i];
    }
    dst[i] = src[i];
}

// GPU-resident KV compressor push + softmax-gated channel pooling + RMSNorm (`head_dim <= 1024`).
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_compressor_push_and_pool(
    const float* kv_in,
    const float* score_in,
    float* kv_state,
    float* score_state,
    const float* norm_w,
    float* out_lat,
    unsigned int ratio,
    unsigned int head_dim,
    unsigned int slot,
    unsigned int do_pool,
    float eps
) {
    __shared__ float smem_p[1024];
    __shared__ float warp_sum[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;

    if (ratio > 1u) {
        for (unsigned int i = tid; i < head_dim; i += 256u) {
            kv_state[(size_t)slot * head_dim + i] = kv_in[i];
            score_state[(size_t)slot * head_dim + i] = score_in[i];
        }
    }
    if (!do_pool) return;

    float sq = 0.0f;
    for (unsigned int i = tid; i < head_dim; i += 256u) {
        float val;
        if (ratio == 1u) {
            val = kv_in[i];
        } else {
            float max_s = -3.402823466e+38f;
            for (unsigned int s = 0; s < ratio; ++s) {
                float sc = score_state[(size_t)s * head_dim + i];
                if (sc > max_s) max_s = sc;
            }
            float sum_e = 0.0f;
            float acc = 0.0f;
            for (unsigned int s = 0; s < ratio; ++s) {
                float e = expf(score_state[(size_t)s * head_dim + i] - max_s);
                sum_e += e;
                acc = fmaf(e, kv_state[(size_t)s * head_dim + i], acc);
            }
            val = acc / sum_e;
        }
        smem_p[i] = val;
        sq = fmaf(val, val, sq);
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) warp_sum[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (unsigned int w = 0; w < 8u; ++w) t += warp_sum[w];
        warp_sum[0] = rsqrtf(t / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = warp_sum[0];
    for (unsigned int i = tid; i < head_dim; i += 256u) {
        out_lat[i] = smem_p[i] * inv * norm_w[i];
    }
}

// Indexer ReLU dot-product scores across `index_n_heads` heads for `comp_len` compressed slots.
// Caches `iq` (`<= 4096` floats = 16 KB) & `iw` in smem and keeps `ik[t]` in registers across all heads!
// When `cand_mask != nullptr` and `cand_mask[t] == 0`, skips scoring and writes `-INFINITY`.
// Grid: `((comp_len + 7) / 8, 1, 1)`, Block: `(32, 8, 1)`.
extern "C" __global__ void ds_indexer_scores(
    const float* iq,
    const float* ik,
    const float* iw,
    const unsigned char* cand_mask,
    float* scores,
    unsigned int index_n_heads,
    unsigned int index_head_dim,
    unsigned int comp_len
) {
    __shared__ float4 smem_iq[1024];
    __shared__ float smem_iw[64];

    unsigned int lane = threadIdx.x;
    unsigned int warp = threadIdx.y;
    unsigned int tid = warp * 32u + lane;
    unsigned int dim4 = index_head_dim >> 2;
    unsigned int iq_f4 = index_n_heads * dim4;
    bool use_smem = (iq_f4 <= 1024u) && (index_n_heads <= 64u);

    if (use_smem) {
        const float4* iq4 = reinterpret_cast<const float4*>(iq);
        for (unsigned int i = tid; i < iq_f4; i += 256u) {
            smem_iq[i] = __ldg(&iq4[i]);
        }
        if (tid < index_n_heads) {
            smem_iw[tid] = __ldg(&iw[tid]);
        }
        __syncthreads();
    }

    unsigned int t = blockIdx.x * 8u + warp;
    if (t >= comp_len) return;
    if (cand_mask != nullptr && cand_mask[t] == 0) {
        if (lane == 0) scores[t] = -__int_as_float(0x7f800000);
        return;
    }

    const float4* k_row = reinterpret_cast<const float4*>(ik + (size_t)t * index_head_dim);
    float total = 0.0f;
    if (dim4 <= 32u) {
        float4 kv = (lane < dim4) ? __ldg(&k_row[lane]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (unsigned int h = 0; h < index_n_heads; ++h) {
            const float4* q_row = use_smem
                ? (smem_iq + (size_t)h * dim4)
                : reinterpret_cast<const float4*>(iq + (size_t)h * index_head_dim);
            float4 qv = (lane < dim4) ? q_row[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            if (lane == 0 && dot > 0.0f) {
                float w = use_smem ? smem_iw[h] : __ldg(&iw[h]);
                total = fmaf(dot, w, total);
            }
        }
    } else {
        for (unsigned int h = 0; h < index_n_heads; ++h) {
            const float4* q_row = use_smem
                ? (smem_iq + (size_t)h * dim4)
                : reinterpret_cast<const float4*>(iq + (size_t)h * index_head_dim);
            float dot = 0.0f;
            for (unsigned int d = lane; d < dim4; d += 32u) {
                float4 qv = q_row[d];
                float4 kv = __ldg(&k_row[d]);
                dot = fmaf(qv.x, kv.x, dot);
                dot = fmaf(qv.y, kv.y, dot);
                dot = fmaf(qv.z, kv.z, dot);
                dot = fmaf(qv.w, kv.w, dot);
            }
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            if (lane == 0 && dot > 0.0f) {
                float w = use_smem ? smem_iw[h] : __ldg(&iw[h]);
                total = fmaf(dot, w, total);
            }
        }
    }
    if (lane == 0) scores[t] = total;
}

// Level-one candidate block selection (`select_candidate_blocks`), exact 4-pass 8-bit Radix Select on GPU.
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_select_candidate_blocks(
    const float* scores,
    float* block_scores,
    unsigned char* cand_mask,
    unsigned int comp_len,
    unsigned int topk_blocks,
    unsigned int block_size
) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int warp_totals[8];
    __shared__ unsigned int sh_prefix;
    __shared__ unsigned int sh_rem_k;
    __shared__ unsigned int sh_total;

    if (comp_len == 0u || block_size == 0u || topk_blocks == 0u) return;
    unsigned int tid = threadIdx.x;
    unsigned int num_blocks = (comp_len + block_size - 1u) / block_size;
    float neg_inf = -__int_as_float(0x7f800000);
    float pos_inf = __int_as_float(0x7f800000);
    unsigned int neg_inf_key = ds_f32_to_ordered_u32(neg_inf);

    // 1. Compute per-block max and pin the newest block to +inf.
    for (unsigned int b = tid; b < num_blocks; b += 256u) {
        unsigned int start = b * block_size;
        unsigned int end = start + block_size;
        if (end > comp_len) end = comp_len;
        float mx = neg_inf;
        for (unsigned int i = start; i < end; ++i) {
            float v = __ldg(&scores[i]);
            if (v > mx) mx = v;
        }
        block_scores[b] = (b == num_blocks - 1u) ? pos_inf : mx;
    }
    __syncthreads();

    unsigned int k = (topk_blocks < num_blocks) ? topk_blocks : num_blocks;
    if (k >= num_blocks) {
        for (unsigned int i = tid; i < comp_len; i += 256u) {
            unsigned int b = i / block_size;
            cand_mask[i] = (block_scores[b] > neg_inf) ? 1u : 0u;
        }
        return;
    }

    // 2. 4-pass 8-bit Radix Select for exact k-th largest block score.
    if (tid == 0) {
        sh_prefix = 0u;
        sh_rem_k = k;
    }
    __syncthreads();
    unsigned int prefix_mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
        unsigned int cur_prefix = sh_prefix;
        for (unsigned int b = tid; b < num_blocks; b += 256u) {
            unsigned int key = ds_f32_to_ordered_u32(block_scores[b]);
            if ((key & prefix_mask) == cur_prefix) {
                atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int rem = sh_rem_k;
            unsigned int chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                unsigned int c = hist[bin];
                if (rem <= c) {
                    chosen = (unsigned int)bin;
                    break;
                }
                rem -= c;
            }
            sh_prefix = cur_prefix | (chosen << shift);
            sh_rem_k = rem;
        }
        prefix_mask |= (0xffu << shift);
        __syncthreads();
    }
    unsigned int threshold = sh_prefix;
    unsigned int eq_budget = sh_rem_k;

    // 3. Mark kept blocks (reusing `block_scores[b]` as 1.0f/0.0f flag) with exact lower-index tie-breaking.
    unsigned int eq_so_far = 0u;
    for (unsigned int base = 0; base < num_blocks; base += 256u) {
        unsigned int b = base + tid;
        unsigned int key = (b < num_blocks) ? ds_f32_to_ordered_u32(block_scores[b]) : 0u;
        unsigned int is_eq = (b < num_blocks && key == threshold) ? 1u : 0u;
        unsigned int eq_rank = eq_so_far + ds_block_excl_scan_u32(is_eq, tid, warp_totals, &sh_total);
        eq_so_far += sh_total;
        if (b < num_blocks) {
            bool keep = ((key > threshold) || (is_eq && eq_rank < eq_budget)) && (key > neg_inf_key);
            block_scores[b] = keep ? 1.0f : 0.0f;
        }
        __syncthreads();
    }

    // 4. Expand per-block keep flags into `cand_mask[0..comp_len]`.
    for (unsigned int i = tid; i < comp_len; i += 256u) {
        unsigned int b = i / block_size;
        cand_mask[i] = (block_scores[b] > 0.5f) ? 1u : 0u;
    }
}

// Exact GPU top-k selection (`select_topk_compressed`) via 4-pass 8-bit Radix Select + parallel order-preserving
// compaction. Matches `deepseek_attn::select_topk_compressed` bit-for-bit including lower-index tie-breaking.
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_select_topk_compressed(
    const float* scores,
    const unsigned char* cand_mask,
    int* out_idxs,
    unsigned int comp_len,
    unsigned int topk,
    unsigned int offset,
    unsigned int pad_to
) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int warp_totals[8];
    __shared__ unsigned int sh_prefix;
    __shared__ unsigned int sh_rem_k;
    __shared__ unsigned int sh_total;

    unsigned int tid = threadIdx.x;
    unsigned int k = (topk < comp_len) ? topk : comp_len;
    if (k < pad_to) {
        for (unsigned int i = k + tid; i < pad_to; i += 256u) {
            out_idxs[i] = -1;
        }
    }
    if (comp_len == 0u || topk == 0u) return;
    float neg_inf = -__int_as_float(0x7f800000);
    unsigned int neg_inf_key = ds_f32_to_ordered_u32(neg_inf);

    if (k >= comp_len) {
        for (unsigned int i = tid; i < comp_len; i += 256u) {
            float v = (cand_mask != nullptr && cand_mask[i] == 0) ? neg_inf : __ldg(&scores[i]);
            out_idxs[i] = (v > neg_inf) ? (int)(i + offset) : -1;
        }
        return;
    }

    if (tid == 0) {
        sh_prefix = 0u;
        sh_rem_k = k;
    }
    __syncthreads();
    unsigned int prefix_mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
        unsigned int cur_prefix = sh_prefix;
        for (unsigned int i = tid; i < comp_len; i += 256u) {
            float v = (cand_mask != nullptr && cand_mask[i] == 0) ? neg_inf : __ldg(&scores[i]);
            unsigned int key = ds_f32_to_ordered_u32(v);
            if ((key & prefix_mask) == cur_prefix) {
                atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int rem = sh_rem_k;
            unsigned int chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                unsigned int c = hist[bin];
                if (rem <= c) {
                    chosen = (unsigned int)bin;
                    break;
                }
                rem -= c;
            }
            sh_prefix = cur_prefix | (chosen << shift);
            sh_rem_k = rem;
        }
        prefix_mask |= (0xffu << shift);
        __syncthreads();
    }
    unsigned int threshold = sh_prefix;
    unsigned int eq_budget = sh_rem_k;

    unsigned int eq_so_far = 0u;
    unsigned int out_so_far = 0u;
    for (unsigned int base = 0; base < comp_len; base += 256u) {
        unsigned int i = base + tid;
        unsigned int key = 0u;
        if (i < comp_len) {
            float v = (cand_mask != nullptr && cand_mask[i] == 0) ? neg_inf : __ldg(&scores[i]);
            key = ds_f32_to_ordered_u32(v);
        }
        unsigned int is_eq = (i < comp_len && key == threshold) ? 1u : 0u;
        unsigned int eq_rank = eq_so_far + ds_block_excl_scan_u32(is_eq, tid, warp_totals, &sh_total);
        eq_so_far += sh_total;

        unsigned int take = (i < comp_len && ((key > threshold) || (is_eq && eq_rank < eq_budget))) ? 1u : 0u;
        unsigned int out_pos = out_so_far + ds_block_excl_scan_u32(take, tid, warp_totals, &sh_total);
        out_so_far += sh_total;
        if (take) {
            out_idxs[out_pos] = (key > neg_inf_key) ? (int)(i + offset) : -1;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void ds_mma_m16n8k16_bf16(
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

// Native Blackwell (`sm_121a`) BF16 Tensor Core batched indexer scoring (`idim == 128`, `ih <= 32`).
// Both `iq` and `ik` are FP4-UE8M0 (exact in BF16), so `m16n8k16` matches the FP32 oracle tightly.
// Loads 64 `ik_bf16` keys ONCE into registers (16 keys per `warp_k` across 2 `N=8` tiles) and
// broadcasts pairs of `iq_bf16` tokens through bank-conflict-free shared memory via coalesced `uint4` loads.
// Grid: `((max_comp + 63) / 64, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_indexer_scores_bf16_tc(
    const unsigned short* __restrict__ iq_bf16,
    const unsigned short* __restrict__ ik_bf16,
    const float* __restrict__ iw,
    float* __restrict__ scores,
    unsigned int ih,
    unsigned int idim,
    unsigned int sub,
    unsigned int score_stride,
    unsigned int pos0,
    unsigned int ratio
) {
    // 32 heads x 68 uint32 (136 BF16s = 128 + 8 pad): `4*g + (lane&3)` bijects onto all 32 SMEM banks.
    __shared__ unsigned int smem_q[2][32 * 68];
    __shared__ float smem_w[2][32];
    __shared__ float smem_sum[2][4][2][16];
    unsigned int max_comp = (pos0 + sub) / ratio;
    if (blockIdx.x * 64u >= max_comp) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int warp_k = warp & 3u;
    unsigned int warp_h = warp >> 2;
    unsigned int g = lane >> 2;
    unsigned int lane_col = lane & 3u;
    unsigned int k_p = lane_col << 1;

    unsigned int key_base = blockIdx.x * 64u + warp_k * 16u;
    unsigned int k0_idx = key_base + g;
    unsigned int k1_idx = key_base + 8u + g;
    const unsigned short* k0_ptr = (k0_idx < max_comp) ? (ik_bf16 + (size_t)k0_idx * idim) : nullptr;
    const unsigned short* k1_ptr = (k1_idx < max_comp) ? (ik_bf16 + (size_t)k1_idx * idim) : nullptr;

    unsigned int kb0_0[8], kb1_0[8], kb0_1[8], kb1_1[8];
    #pragma unroll
    for (unsigned int kt = 0u; kt < 8u; ++kt) {
        unsigned int off = kt * 16u + k_p;
        kb0_0[kt] = k0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k0_ptr + off)) : 0u;
        kb1_0[kt] = k0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k0_ptr + off + 8u)) : 0u;
        kb0_1[kt] = k1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k1_ptr + off)) : 0u;
        kb1_1[kt] = k1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k1_ptr + off + 8u)) : 0u;
    }

    unsigned int h0 = warp_h * 16u + g;
    unsigned int h1 = h0 + 8u;
    unsigned int col0 = lane_col << 1;
    unsigned int col1 = col0 + 1u;

    for (unsigned int b0 = 0u; b0 < sub; b0 += 2u) {
        unsigned int pair_n = (b0 + 1u < sub) ? 2u : 1u;
        for (unsigned int p = 0u; p < pair_n; ++p) {
            unsigned int b = b0 + p;
            const unsigned short* q_base = iq_bf16 + (size_t)b * ih * idim;
            #pragma unroll
            for (unsigned int step = 0u; step < 2u; ++step) {
                unsigned int u = tid + step * 256u;
                unsigned int row = u >> 4;
                unsigned int vcol = u & 15u;
                uint4 v = (row < ih)
                    ? __ldg(reinterpret_cast<const uint4*>(q_base + (size_t)row * idim) + vcol)
                    : make_uint4(0u, 0u, 0u, 0u);
                unsigned int dst = row * 68u + (vcol << 2);
                smem_q[p][dst]      = v.x;
                smem_q[p][dst + 1u] = v.y;
                smem_q[p][dst + 2u] = v.z;
                smem_q[p][dst + 3u] = v.w;
            }
            if (tid < 32u) {
                smem_w[p][tid] = (tid < ih) ? __ldg(&iw[(size_t)b * ih + tid]) : 0.0f;
            }
        }
        __syncthreads();

        for (unsigned int p = 0u; p < pair_n; ++p) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            const unsigned int* q0_s = &smem_q[p][h0 * 68u + lane_col];
            const unsigned int* q1_s = &smem_q[p][h1 * 68u + lane_col];
            #pragma unroll
            for (unsigned int kt = 0u; kt < 8u; ++kt) {
                unsigned int off = kt * 8u;
                unsigned int a0 = q0_s[off];
                unsigned int a2 = q0_s[off + 4u];
                unsigned int a1 = q1_s[off];
                unsigned int a3 = q1_s[off + 4u];
                ds_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, kb0_0[kt], kb1_0[kt]);
                ds_mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, kb0_1[kt], kb1_1[kt]);
            }
            float w0 = smem_w[p][h0];
            float w1 = smem_w[p][h1];
            float s0_c0 = fmaxf(d0, 0.0f) * w0 + fmaxf(d2, 0.0f) * w1;
            float s0_c1 = fmaxf(d1, 0.0f) * w0 + fmaxf(d3, 0.0f) * w1;
            float s1_c0 = fmaxf(e0, 0.0f) * w0 + fmaxf(e2, 0.0f) * w1;
            float s1_c1 = fmaxf(e1, 0.0f) * w0 + fmaxf(e3, 0.0f) * w1;
            s0_c0 += __shfl_xor_sync(0xffffffffu, s0_c0, 16);
            s0_c1 += __shfl_xor_sync(0xffffffffu, s0_c1, 16);
            s1_c0 += __shfl_xor_sync(0xffffffffu, s1_c0, 16);
            s1_c1 += __shfl_xor_sync(0xffffffffu, s1_c1, 16);
            s0_c0 += __shfl_xor_sync(0xffffffffu, s0_c0, 8);
            s0_c1 += __shfl_xor_sync(0xffffffffu, s0_c1, 8);
            s1_c0 += __shfl_xor_sync(0xffffffffu, s1_c0, 8);
            s1_c1 += __shfl_xor_sync(0xffffffffu, s1_c1, 8);
            s0_c0 += __shfl_xor_sync(0xffffffffu, s0_c0, 4);
            s0_c1 += __shfl_xor_sync(0xffffffffu, s0_c1, 4);
            s1_c0 += __shfl_xor_sync(0xffffffffu, s1_c0, 4);
            s1_c1 += __shfl_xor_sync(0xffffffffu, s1_c1, 4);
            if (g == 0u) {
                smem_sum[p][warp_k][warp_h][col0]      = s0_c0;
                smem_sum[p][warp_k][warp_h][col1]      = s0_c1;
                smem_sum[p][warp_k][warp_h][8u + col0] = s1_c0;
                smem_sum[p][warp_k][warp_h][8u + col1] = s1_c1;
            }
        }
        __syncthreads();
        if (warp_h == 0u && lane < 16u) {
            unsigned int key_abs = key_base + lane;
            for (unsigned int p = 0u; p < pair_n; ++p) {
                unsigned int b = b0 + p;
                unsigned int comp_b = (pos0 + b + 1u) / ratio;
                if (key_abs < comp_b) {
                    scores[(size_t)b * score_stride + key_abs] =
                        smem_sum[p][warp_k][0][lane] + smem_sum[p][warp_k][1][lane];
                }
            }
        }
        if (b0 + 2u < sub) __syncthreads();
    }
}

// Native Blackwell (`sm_121a`) BF16 Tensor Core compact-candidate indexer (`idim == 128`, `ih <= 32`).
// Only scores the `cand_counts[b]` (<= 16,384) surviving candidates instead of all `max_seq` slots.
// Scores 64 candidates per CTA while broadcasting `iq_bf16[b]` through bank-conflict-free shared memory.
// Grid: `((cand_cap + 63) / 64, sub, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_indexer_scores_bf16_tc_cands(
    const unsigned short* __restrict__ iq_bf16,
    const unsigned short* __restrict__ ik_bf16,
    const float* __restrict__ iw,
    const int* __restrict__ cand_idxs,
    const unsigned int* __restrict__ cand_counts,
    float* __restrict__ scores,
    unsigned int ih,
    unsigned int idim,
    unsigned int cand_cap,
    unsigned int score_stride
) {
    __shared__ unsigned int smem_q[32 * 68];
    __shared__ float smem_w[32];
    __shared__ float smem_sum[4][2][16];
    unsigned int b = blockIdx.y;
    unsigned int n_cands = cand_counts[b];
    if (blockIdx.x * 64u >= n_cands) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int warp_k = warp & 3u;
    unsigned int warp_h = warp >> 2;
    unsigned int g = lane >> 2;
    unsigned int lane_col = lane & 3u;
    unsigned int k_p = lane_col << 1;

    const unsigned short* q_base = iq_bf16 + (size_t)b * ih * idim;
    #pragma unroll
    for (unsigned int step = 0u; step < 2u; ++step) {
        unsigned int u = tid + step * 256u;
        unsigned int row = u >> 4;
        unsigned int vcol = u & 15u;
        uint4 v = (row < ih)
            ? __ldg(reinterpret_cast<const uint4*>(q_base + (size_t)row * idim) + vcol)
            : make_uint4(0u, 0u, 0u, 0u);
        unsigned int dst = row * 68u + (vcol << 2);
        smem_q[dst]      = v.x;
        smem_q[dst + 1u] = v.y;
        smem_q[dst + 2u] = v.z;
        smem_q[dst + 3u] = v.w;
    }
    if (tid < 32u) {
        smem_w[tid] = (tid < ih) ? __ldg(&iw[(size_t)b * ih + tid]) : 0.0f;
    }
    __syncthreads();

    unsigned int ci_base = blockIdx.x * 64u + warp_k * 16u;
    unsigned int ci0 = ci_base + g;
    unsigned int ci1 = ci_base + 8u + g;
    int slot0 = (ci0 < n_cands) ? cand_idxs[(size_t)b * cand_cap + ci0] : -1;
    int slot1 = (ci1 < n_cands) ? cand_idxs[(size_t)b * cand_cap + ci1] : -1;
    const unsigned short* k0_ptr = (slot0 >= 0) ? (ik_bf16 + (size_t)slot0 * idim) : nullptr;
    const unsigned short* k1_ptr = (slot1 >= 0) ? (ik_bf16 + (size_t)slot1 * idim) : nullptr;

    unsigned int h0 = warp_h * 16u + g;
    unsigned int h1 = h0 + 8u;
    const unsigned int* q0_s = &smem_q[h0 * 68u + lane_col];
    const unsigned int* q1_s = &smem_q[h1 * 68u + lane_col];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    #pragma unroll
    for (unsigned int kt = 0u; kt < 8u; ++kt) {
        unsigned int off_s = kt * 8u;
        unsigned int a0 = q0_s[off_s];
        unsigned int a2 = q0_s[off_s + 4u];
        unsigned int a1 = q1_s[off_s];
        unsigned int a3 = q1_s[off_s + 4u];
        unsigned int off_k = kt * 16u + k_p;
        unsigned int b0_0 = k0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k0_ptr + off_k)) : 0u;
        unsigned int b1_0 = k0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k0_ptr + off_k + 8u)) : 0u;
        unsigned int b0_1 = k1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k1_ptr + off_k)) : 0u;
        unsigned int b1_1 = k1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k1_ptr + off_k + 8u)) : 0u;
        ds_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b1_0);
        ds_mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b0_1, b1_1);
    }
    float w0 = smem_w[h0];
    float w1 = smem_w[h1];
    float s0_c0 = fmaxf(d0, 0.0f) * w0 + fmaxf(d2, 0.0f) * w1;
    float s0_c1 = fmaxf(d1, 0.0f) * w0 + fmaxf(d3, 0.0f) * w1;
    float s1_c0 = fmaxf(e0, 0.0f) * w0 + fmaxf(e2, 0.0f) * w1;
    float s1_c1 = fmaxf(e1, 0.0f) * w0 + fmaxf(e3, 0.0f) * w1;
    s0_c0 += __shfl_xor_sync(0xffffffffu, s0_c0, 16);
    s0_c1 += __shfl_xor_sync(0xffffffffu, s0_c1, 16);
    s1_c0 += __shfl_xor_sync(0xffffffffu, s1_c0, 16);
    s1_c1 += __shfl_xor_sync(0xffffffffu, s1_c1, 16);
    s0_c0 += __shfl_xor_sync(0xffffffffu, s0_c0, 8);
    s0_c1 += __shfl_xor_sync(0xffffffffu, s0_c1, 8);
    s1_c0 += __shfl_xor_sync(0xffffffffu, s1_c0, 8);
    s1_c1 += __shfl_xor_sync(0xffffffffu, s1_c1, 8);
    s0_c0 += __shfl_xor_sync(0xffffffffu, s0_c0, 4);
    s0_c1 += __shfl_xor_sync(0xffffffffu, s0_c1, 4);
    s1_c0 += __shfl_xor_sync(0xffffffffu, s1_c0, 4);
    s1_c1 += __shfl_xor_sync(0xffffffffu, s1_c1, 4);
    unsigned int col0 = lane_col << 1;
    if (g == 0u) {
        smem_sum[warp_k][warp_h][col0]           = s0_c0;
        smem_sum[warp_k][warp_h][col0 + 1u]      = s0_c1;
        smem_sum[warp_k][warp_h][8u + col0]      = s1_c0;
        smem_sum[warp_k][warp_h][8u + col0 + 1u] = s1_c1;
    }
    __syncthreads();
    if (warp_h == 0u && lane < 16u && ci_base + lane < n_cands) {
        scores[(size_t)b * score_stride + ci_base + lane] =
            smem_sum[warp_k][0][lane] + smem_sum[warp_k][1][lane];
    }
}

// Hardware Blackwell (`sm_121a`) block-scaled MXFP4 x MXFP4 -> FP32 MMA (`m16n8k64`, UE8M0 block-32).
// `BID == 0` selects bytes `[0, 1]` of `sfa`/`sfb` (`k = 0..63`); `BID == 2` selects bytes `[2, 3]` (`k = 64..127`).
template <int BID>
__device__ __forceinline__ void ds_mma_mxf4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb
) {
    if constexpr (BID == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
        );
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {2, 0}, %11, {2, 0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
        );
    }
}

// Native Blackwell (`sm_121a`) MXFP4 x MXFP4 (`m16n8k64`) batched indexer scoring (`idim == 128`, `ih <= 32`).
// Both `iq_mxf4` and `ik_mxf4` use lossless packed 80-byte rows (`64B` E2M1 codes + `4B` UE8M0 scales + `12B` pad).
// Loads 128 keys ONCE into registers (32 keys per `warp_k`, only 20 regs/thread) and broadcasts groups of 4 tokens
// of `iq_mxf4` through bank-conflict-free shared memory (`20`-uint32 row stride, 15 KiB SMEM).
// Grid: `((max_comp + 127) / 128, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_indexer_scores_mxf4_tc(
    const unsigned char* __restrict__ iq_mxf4,
    const unsigned char* __restrict__ ik_mxf4,
    const float* __restrict__ iw,
    float* __restrict__ scores,
    unsigned int ih,
    unsigned int sub,
    unsigned int score_stride,
    unsigned int pos0,
    unsigned int ratio
) {
    __shared__ unsigned int smem_q[4][32 * 20];
    __shared__ unsigned int smem_qs[4][32];
    __shared__ float smem_w[4][32];
    __shared__ float smem_sum[4][4][2][32];

    unsigned int max_comp = (pos0 + sub) / ratio;
    if (blockIdx.x * 128u >= max_comp) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int warp_k = warp & 3u;
    unsigned int warp_h = warp >> 2;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    unsigned int key_base = blockIdx.x * 128u + warp_k * 32u;
    unsigned int kb0[4], kb1[4], kb2[4], kb3[4], ksf[4];
    #pragma unroll
    for (unsigned int kt = 0u; kt < 4u; ++kt) {
        unsigned int k_idx = key_base + kt * 8u + g;
        const unsigned char* kp = (k_idx < max_comp) ? (ik_mxf4 + (size_t)k_idx * 80u) : nullptr;
        const unsigned int* ku = reinterpret_cast<const unsigned int*>(kp);
        kb0[kt] = kp ? __ldg(&ku[t]) : 0u;
        kb1[kt] = kp ? __ldg(&ku[4u + t]) : 0u;
        kb2[kt] = kp ? __ldg(&ku[8u + t]) : 0u;
        kb3[kt] = kp ? __ldg(&ku[12u + t]) : 0u;
        ksf[kt] = kp ? __ldg(reinterpret_cast<const unsigned int*>(kp + 64u)) : 0x7f7f7f7fu;
    }

    unsigned int h0 = warp_h * 16u + g;
    unsigned int h1 = h0 + 8u;
    unsigned int col0 = t << 1;
    unsigned int col1 = col0 + 1u;

    for (unsigned int b0 = 0u; b0 < sub; b0 += 4u) {
        unsigned int grp_n = (b0 + 4u <= sub) ? 4u : (sub - b0);
        #pragma unroll
        for (unsigned int step = 0u; step < 2u; ++step) {
            unsigned int u = tid + step * 256u;
            unsigned int p = u >> 7;
            unsigned int rem = u & 127u;
            unsigned int row = rem >> 2;
            unsigned int vcol = rem & 3u;
            if (p < grp_n) {
                uint4 v = (row < ih)
                    ? __ldg(reinterpret_cast<const uint4*>(iq_mxf4 + ((size_t)(b0 + p) * ih + row) * 80u) + vcol)
                    : make_uint4(0u, 0u, 0u, 0u);
                unsigned int dst = row * 20u + (vcol << 2);
                smem_q[p][dst]      = v.x;
                smem_q[p][dst + 1u] = v.y;
                smem_q[p][dst + 2u] = v.z;
                smem_q[p][dst + 3u] = v.w;
            }
        }
        if (tid < grp_n * 32u) {
            unsigned int p = tid >> 5;
            unsigned int row = tid & 31u;
            smem_qs[p][row] = (row < ih)
                ? __ldg(reinterpret_cast<const unsigned int*>(iq_mxf4 + ((size_t)(b0 + p) * ih + row) * 80u + 64u))
                : 0x7f7f7f7fu;
            smem_w[p][row] = (row < ih) ? __ldg(&iw[(size_t)(b0 + p) * ih + row]) : 0.0f;
        }
        __syncthreads();

        for (unsigned int p = 0u; p < grp_n; ++p) {
            const unsigned int* q0 = &smem_q[p][h0 * 20u];
            const unsigned int* q1 = &smem_q[p][h1 * 20u];
            unsigned int a0 = q0[t],      a1 = q1[t],      a2 = q0[4u + t],  a3 = q1[4u + t];
            unsigned int a4 = q0[8u + t], a5 = q1[8u + t], a6 = q0[12u + t], a7 = q1[12u + t];
            unsigned int sfa = (t & 1u) ? smem_qs[p][h1] : smem_qs[p][h0];
            float w0 = smem_w[p][h0];
            float w1 = smem_w[p][h1];
            #pragma unroll
            for (unsigned int kt = 0u; kt < 4u; ++kt) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                ds_mma_mxf4_m16n8k64<0>(d0, d1, d2, d3, a0, a1, a2, a3, kb0[kt], kb1[kt], sfa, ksf[kt]);
                ds_mma_mxf4_m16n8k64<2>(d0, d1, d2, d3, a4, a5, a6, a7, kb2[kt], kb3[kt], sfa, ksf[kt]);
                float s_c0 = fmaxf(d0, 0.0f) * w0 + fmaxf(d2, 0.0f) * w1;
                float s_c1 = fmaxf(d1, 0.0f) * w0 + fmaxf(d3, 0.0f) * w1;
                s_c0 += __shfl_xor_sync(0xffffffffu, s_c0, 16);
                s_c1 += __shfl_xor_sync(0xffffffffu, s_c1, 16);
                s_c0 += __shfl_xor_sync(0xffffffffu, s_c0, 8);
                s_c1 += __shfl_xor_sync(0xffffffffu, s_c1, 8);
                s_c0 += __shfl_xor_sync(0xffffffffu, s_c0, 4);
                s_c1 += __shfl_xor_sync(0xffffffffu, s_c1, 4);
                if (g == 0u) {
                    smem_sum[p][warp_k][warp_h][kt * 8u + col0] = s_c0;
                    smem_sum[p][warp_k][warp_h][kt * 8u + col1] = s_c1;
                }
            }
        }
        __syncthreads();
        if (warp_h == 0u) {
            unsigned int key_abs = key_base + lane;
            for (unsigned int p = 0u; p < grp_n; ++p) {
                unsigned int b = b0 + p;
                unsigned int comp_b = (pos0 + b + 1u) / ratio;
                if (key_abs < comp_b) {
                    scores[(size_t)b * score_stride + key_abs] =
                        smem_sum[p][warp_k][0][lane] + smem_sum[p][warp_k][1][lane];
                }
            }
        }
        if (b0 + 4u < sub) __syncthreads();
    }
}

// Native Blackwell (`sm_121a`) MXFP4 x MXFP4 (`m16n8k64`) compact-candidate indexer (`idim == 128`, `ih <= 32`).
// Scores 128 candidates per CTA while broadcasting `iq_mxf4[b]` through bank-conflict-free shared memory.
// Grid: `((cand_cap + 127) / 128, sub, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_indexer_scores_mxf4_tc_cands(
    const unsigned char* __restrict__ iq_mxf4,
    const unsigned char* __restrict__ ik_mxf4,
    const float* __restrict__ iw,
    const int* __restrict__ cand_idxs,
    const unsigned int* __restrict__ cand_counts,
    float* __restrict__ scores,
    unsigned int ih,
    unsigned int cand_cap,
    unsigned int score_stride
) {
    __shared__ unsigned int smem_q[32 * 20];
    __shared__ unsigned int smem_qs[32];
    __shared__ float smem_w[32];
    __shared__ float smem_sum[4][2][32];

    unsigned int b = blockIdx.y;
    unsigned int n_cands = cand_counts[b];
    if (blockIdx.x * 128u >= n_cands) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int warp_k = warp & 3u;
    unsigned int warp_h = warp >> 2;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 128u) {
        unsigned int row = tid >> 2;
        unsigned int vcol = tid & 3u;
        uint4 v = (row < ih)
            ? __ldg(reinterpret_cast<const uint4*>(iq_mxf4 + ((size_t)b * ih + row) * 80u) + vcol)
            : make_uint4(0u, 0u, 0u, 0u);
        unsigned int dst = row * 20u + (vcol << 2);
        smem_q[dst]      = v.x;
        smem_q[dst + 1u] = v.y;
        smem_q[dst + 2u] = v.z;
        smem_q[dst + 3u] = v.w;
    }
    if (tid < 32u) {
        smem_qs[tid] = (tid < ih)
            ? __ldg(reinterpret_cast<const unsigned int*>(iq_mxf4 + ((size_t)b * ih + tid) * 80u + 64u))
            : 0x7f7f7f7fu;
        smem_w[tid] = (tid < ih) ? __ldg(&iw[(size_t)b * ih + tid]) : 0.0f;
    }
    __syncthreads();

    unsigned int ci_base = blockIdx.x * 128u + warp_k * 32u;
    unsigned int h0 = warp_h * 16u + g;
    unsigned int h1 = h0 + 8u;
    const unsigned int* q0 = &smem_q[h0 * 20u];
    const unsigned int* q1 = &smem_q[h1 * 20u];
    unsigned int a0 = q0[t],      a1 = q1[t],      a2 = q0[4u + t],  a3 = q1[4u + t];
    unsigned int a4 = q0[8u + t], a5 = q1[8u + t], a6 = q0[12u + t], a7 = q1[12u + t];
    unsigned int sfa = (t & 1u) ? smem_qs[h1] : smem_qs[h0];
    float w0 = smem_w[h0];
    float w1 = smem_w[h1];
    unsigned int col0 = t << 1;
    unsigned int col1 = col0 + 1u;

    #pragma unroll
    for (unsigned int kt = 0u; kt < 4u; ++kt) {
        unsigned int ci = ci_base + kt * 8u + g;
        int slot = (ci < n_cands) ? cand_idxs[(size_t)b * cand_cap + ci] : -1;
        const unsigned char* kp = (slot >= 0) ? (ik_mxf4 + (size_t)slot * 80u) : nullptr;
        const unsigned int* ku = reinterpret_cast<const unsigned int*>(kp);
        unsigned int kb0 = kp ? __ldg(&ku[t]) : 0u;
        unsigned int kb1 = kp ? __ldg(&ku[4u + t]) : 0u;
        unsigned int kb2 = kp ? __ldg(&ku[8u + t]) : 0u;
        unsigned int kb3 = kp ? __ldg(&ku[12u + t]) : 0u;
        unsigned int ksf = kp ? __ldg(reinterpret_cast<const unsigned int*>(kp + 64u)) : 0x7f7f7f7fu;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        ds_mma_mxf4_m16n8k64<0>(d0, d1, d2, d3, a0, a1, a2, a3, kb0, kb1, sfa, ksf);
        ds_mma_mxf4_m16n8k64<2>(d0, d1, d2, d3, a4, a5, a6, a7, kb2, kb3, sfa, ksf);
        float s_c0 = fmaxf(d0, 0.0f) * w0 + fmaxf(d2, 0.0f) * w1;
        float s_c1 = fmaxf(d1, 0.0f) * w0 + fmaxf(d3, 0.0f) * w1;
        s_c0 += __shfl_xor_sync(0xffffffffu, s_c0, 16);
        s_c1 += __shfl_xor_sync(0xffffffffu, s_c1, 16);
        s_c0 += __shfl_xor_sync(0xffffffffu, s_c0, 8);
        s_c1 += __shfl_xor_sync(0xffffffffu, s_c1, 8);
        s_c0 += __shfl_xor_sync(0xffffffffu, s_c0, 4);
        s_c1 += __shfl_xor_sync(0xffffffffu, s_c1, 4);
        if (g == 0u) {
            smem_sum[warp_k][warp_h][kt * 8u + col0] = s_c0;
            smem_sum[warp_k][warp_h][kt * 8u + col1] = s_c1;
        }
    }
    __syncthreads();
    if (warp_h == 0u && ci_base + lane < n_cands) {
        scores[(size_t)b * score_stride + ci_base + lane] =
            smem_sum[warp_k][0][lane] + smem_sum[warp_k][1][lane];
    }
}

// Generic BF16 batched indexer scoring for arbitrary `(ih, idim)` (full or compact candidates).
// Grid: `((max_len + 7) / 8, sub, 1)`, Block: `(32, 8, 1)`.
extern "C" __global__ void ds_indexer_scores_bf16_batch(
    const unsigned short* __restrict__ iq_bf16,
    const unsigned short* __restrict__ ik_bf16,
    const float* __restrict__ iw,
    const int* __restrict__ cand_idxs,
    const unsigned int* __restrict__ cand_counts,
    float* __restrict__ scores,
    unsigned int ih,
    unsigned int idim,
    unsigned int cand_cap,
    unsigned int score_stride,
    unsigned int pos0,
    unsigned int ratio
) {
    unsigned int b = blockIdx.y;
    unsigned int len = cand_counts ? cand_counts[b] : ((pos0 + b + 1u) / ratio);
    unsigned int warp = threadIdx.y;
    unsigned int lane = threadIdx.x;
    unsigned int idx = blockIdx.x * 8u + warp;
    if (idx >= len) return;

    int slot = cand_idxs ? cand_idxs[(size_t)b * cand_cap + idx] : (int)idx;
    if (slot < 0) {
        if (lane == 0u) scores[(size_t)b * score_stride + idx] = -__int_as_float(0x7f800000);
        return;
    }

    const unsigned short* k_row = ik_bf16 + (size_t)slot * idim;
    const unsigned short* q_base = iq_bf16 + (size_t)b * ih * idim;
    const float* iw_b = iw + (size_t)b * ih;
    float total = 0.0f;
    for (unsigned int h = 0u; h < ih; ++h) {
        const unsigned short* q_row = q_base + (size_t)h * idim;
        float dot = 0.0f;
        for (unsigned int d = lane; d < idim; d += 32u) {
            float qv = ds_bf16_to_f32(__ldg(&q_row[d]));
            float kv = ds_bf16_to_f32(__ldg(&k_row[d]));
            dot = fmaf(qv, kv, dot);
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (lane == 0u && dot > 0.0f) {
            total = fmaf(dot, __ldg(&iw_b[h]), total);
        }
    }
    if (lane == 0u) scores[(size_t)b * score_stride + idx] = total;
}

__device__ __forceinline__ unsigned int ds_block512_excl_scan_u32(
    unsigned int flag,
    unsigned int tid,
    unsigned int* warp_totals,
    unsigned int* out_total
) {
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int mask = __ballot_sync(0xffffffffu, flag != 0u);
    unsigned int in_warp = __popc(mask & ((1u << lane) - 1u));
    if (lane == 31u) warp_totals[warp] = in_warp + flag;
    __syncthreads();
    if (tid == 0u) {
        unsigned int s = 0u;
        for (unsigned int w = 0u; w < 16u; ++w) {
            unsigned int c = warp_totals[w];
            warp_totals[w] = s;
            s += c;
        }
        *out_total = s;
    }
    __syncthreads();
    return warp_totals[warp] + in_warp;
}

__device__ __forceinline__ unsigned int ds_block512_excl_scan_sum_u32(
    unsigned int val,
    unsigned int tid,
    unsigned int* warp_totals,
    unsigned int* out_total
) {
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int x = val;
    #pragma unroll
    for (unsigned int off = 1u; off < 32u; off <<= 1) {
        unsigned int n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += n;
    }
    unsigned int in_warp_excl = x - val;
    if (lane == 31u) warp_totals[warp] = x;
    __syncthreads();
    if (tid == 0u) {
        unsigned int s = 0u;
        for (unsigned int w = 0u; w < 16u; ++w) {
            unsigned int c = warp_totals[w];
            warp_totals[w] = s;
            s += c;
        }
        *out_total = s;
    }
    __syncthreads();
    return warp_totals[warp] + in_warp_excl;
}

__device__ __forceinline__ void ds_warp_hist_add(unsigned int* hist, unsigned int bin, unsigned int lane, bool pred) {
    unsigned int active = __activemask();
    unsigned int pmask = __ballot_sync(active, pred);
    if (pred) {
        unsigned int m = __match_any_sync(pmask, bin);
        if (lane == (unsigned int)(__ffs(m) - 1)) {
            atomicAdd(&hist[bin], __popc(m));
        }
    }
}

// Batched 512-thread warp-aggregated radix candidate block selection emitting compact ascending
// `cand_idxs[b, 0..cand_counts[b]]` (<= `topk_blocks * block_size`).
// Grid: `(sub, 1, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ void ds_select_candidate_blocks_batch(
    const float* __restrict__ scores,
    float* __restrict__ block_scores,
    int* __restrict__ cand_idxs,
    unsigned int* __restrict__ cand_counts,
    unsigned int score_stride,
    unsigned int block_stride,
    unsigned int cand_cap,
    unsigned int pos0,
    unsigned int ratio,
    unsigned int topk_blocks,
    unsigned int block_size
) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int warp_totals[16];
    __shared__ unsigned int sh_prefix;
    __shared__ unsigned int sh_rem_k;
    __shared__ unsigned int sh_total;

    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int comp_len = (pos0 + b + 1u) / ratio;
    if (comp_len == 0u || block_size == 0u || topk_blocks == 0u) {
        if (tid == 0u) cand_counts[b] = 0u;
        return;
    }

    const float* sc_b = scores + (size_t)b * score_stride;
    float* bs_b = block_scores + (size_t)b * block_stride;
    int* ci_b = cand_idxs + (size_t)b * cand_cap;

    unsigned int num_blocks = (comp_len + block_size - 1u) / block_size;
    float neg_inf = -__int_as_float(0x7f800000);
    float pos_inf = __int_as_float(0x7f800000);
    unsigned int neg_inf_key = ds_f32_to_ordered_u32(neg_inf);
    bool sc_aligned = (((uintptr_t)sc_b) & 15u) == 0u;
    const float4* sc4 = reinterpret_cast<const float4*>(sc_b);

    for (unsigned int blk = tid; blk < num_blocks; blk += 512u) {
        if (blk == num_blocks - 1u) {
            bs_b[blk] = pos_inf;
        } else if (block_size == 8u && sc_aligned) {
            float4 a = __ldg(&sc4[blk * 2u]);
            float4 c = __ldg(&sc4[blk * 2u + 1u]);
            float mx = neg_inf;
            if (a.x > mx) mx = a.x;
            if (a.y > mx) mx = a.y;
            if (a.z > mx) mx = a.z;
            if (a.w > mx) mx = a.w;
            if (c.x > mx) mx = c.x;
            if (c.y > mx) mx = c.y;
            if (c.z > mx) mx = c.z;
            if (c.w > mx) mx = c.w;
            bs_b[blk] = mx;
        } else {
            unsigned int start = blk * block_size;
            unsigned int end = start + block_size;
            if (end > comp_len) end = comp_len;
            float mx = neg_inf;
            for (unsigned int i = start; i < end; ++i) {
                float v = __ldg(&sc_b[i]);
                if (v > mx) mx = v;
            }
            bs_b[blk] = mx;
        }
    }
    __syncthreads();

    unsigned int k = (topk_blocks < num_blocks) ? topk_blocks : num_blocks;
    if (k >= num_blocks) {
        for (unsigned int blk = tid; blk < num_blocks; blk += 512u) {
            bs_b[blk] = (bs_b[blk] > neg_inf) ? 1.0f : 0.0f;
        }
        __syncthreads();
    } else {
        if (tid == 0u) {
            sh_prefix = 0u;
            sh_rem_k = k;
        }
        __syncthreads();
        unsigned int prefix_mask = 0u;
        bool bs_aligned = (((uintptr_t)bs_b) & 15u) == 0u;
        unsigned int bs_vec = bs_aligned ? (num_blocks >> 2) : 0u;
        const float4* bs4 = reinterpret_cast<const float4*>(bs_b);
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256u) hist[tid] = 0u;
            __syncthreads();
            unsigned int cur_prefix = sh_prefix;
            for (unsigned int v = tid; v < bs_vec; v += 512u) {
                float4 f = __ldg(&bs4[v]);
                unsigned int k0 = ds_f32_to_ordered_u32(f.x);
                unsigned int k1 = ds_f32_to_ordered_u32(f.y);
                unsigned int k2 = ds_f32_to_ordered_u32(f.z);
                unsigned int k3 = ds_f32_to_ordered_u32(f.w);
                ds_warp_hist_add(hist, (k0 >> shift) & 0xffu, lane, (k0 & prefix_mask) == cur_prefix);
                ds_warp_hist_add(hist, (k1 >> shift) & 0xffu, lane, (k1 & prefix_mask) == cur_prefix);
                ds_warp_hist_add(hist, (k2 >> shift) & 0xffu, lane, (k2 & prefix_mask) == cur_prefix);
                ds_warp_hist_add(hist, (k3 >> shift) & 0xffu, lane, (k3 & prefix_mask) == cur_prefix);
            }
            for (unsigned int blk = (bs_vec << 2) + tid; blk < num_blocks; blk += 512u) {
                unsigned int key = ds_f32_to_ordered_u32(bs_b[blk]);
                ds_warp_hist_add(hist, (key >> shift) & 0xffu, lane, (key & prefix_mask) == cur_prefix);
            }
            __syncthreads();
            if (tid == 0u) {
                unsigned int rem = sh_rem_k;
                unsigned int chosen = 0u;
                for (int bin = 255; bin >= 0; --bin) {
                    unsigned int c = hist[bin];
                    if (rem <= c) {
                        chosen = (unsigned int)bin;
                        break;
                    }
                    rem -= c;
                }
                sh_prefix = cur_prefix | (chosen << shift);
                sh_rem_k = rem;
            }
            prefix_mask |= (0xffu << shift);
            __syncthreads();
        }
        unsigned int threshold = sh_prefix;
        unsigned int eq_budget = sh_rem_k;
        unsigned int eq_so_far = 0u;
        for (unsigned int base = 0u; base < num_blocks; base += 512u) {
            unsigned int blk = base + tid;
            unsigned int key = (blk < num_blocks) ? ds_f32_to_ordered_u32(bs_b[blk]) : 0u;
            unsigned int is_eq = (blk < num_blocks && key == threshold) ? 1u : 0u;
            unsigned int eq_rank = eq_so_far;
            if (__syncthreads_or(is_eq)) {
                eq_rank = eq_so_far + ds_block512_excl_scan_u32(is_eq, tid, warp_totals, &sh_total);
                eq_so_far += sh_total;
            }
            if (blk < num_blocks) {
                bool keep = ((key > threshold) || (is_eq && eq_rank < eq_budget)) && (key > neg_inf_key);
                bs_b[blk] = keep ? 1.0f : 0.0f;
            }
        }
        __syncthreads();
    }

    // Compact kept slots in ascending order into `cand_idxs[b, 0..out_so_far]`.
    unsigned int out_so_far = 0u;
    for (unsigned int base = 0u; base < comp_len; base += 512u) {
        unsigned int i = base + tid;
        unsigned int keep = (i < comp_len && bs_b[i / block_size] > 0.5f) ? 1u : 0u;
        if (!__syncthreads_or(keep)) continue;
        unsigned int dst = out_so_far + ds_block512_excl_scan_u32(keep, tid, warp_totals, &sh_total);
        if (keep && dst < cand_cap) {
            ci_b[dst] = (int)i;
        }
        out_so_far += sh_total;
        __syncthreads();
    }
    if (tid == 0u) {
        cand_counts[b] = (out_so_far < cand_cap) ? out_so_far : cand_cap;
    }
}

// Batched 512-thread 2-pass exact radix top-k over full `scores[b, 0..comp_len]` or compact
// candidates (`cand_idxs[b, 0..cand_counts[b]]`).
// Pass 1 computes an 11-bit MSB histogram (2048 bins) using warp-level `__match_any_sync`
// aggregation to eliminate atomic contention. When the threshold bin holds <= 2048 elements
// and `k <= 1024`, Pass 2 filters `scores` once into SMEM and resolves exact ties + ascending
// merge entirely in SMEM (2 DRAM reads instead of 5). Falls back to 2 additional radix passes
// + gather when the threshold bin overflows SMEM. Bit-exact with `deepseek_attn::select_topk_compressed`.
// Grid: `(sub, 1, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ void ds_select_topk_compressed_batch(
    const float* __restrict__ scores,
    const int* __restrict__ cand_idxs,
    const unsigned int* __restrict__ cand_counts,
    int* __restrict__ out_idxs,
    unsigned int score_stride,
    unsigned int cand_cap,
    unsigned int out_stride,
    unsigned int pos0,
    unsigned int ratio,
    unsigned int topk,
    unsigned int offset,
    unsigned int pad_to
) {
    __shared__ unsigned int hist[2048];
    __shared__ unsigned int eq_keys[2048];
    __shared__ unsigned int eq_idxs[2048];
    __shared__ unsigned int gt_idxs[1024];
    __shared__ unsigned int warp_totals[16];
    __shared__ unsigned int sh_bin;
    __shared__ unsigned int sh_gt_count;
    __shared__ unsigned int sh_eq_count;
    __shared__ unsigned int sh_need;
    __shared__ unsigned int sh_prefix;
    __shared__ unsigned int sh_rem_k;
    __shared__ unsigned int sh_total;

    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;

    unsigned int comp_len = cand_counts ? cand_counts[b] : ((pos0 + b + 1u) / ratio);
    const float* sc_b = scores + (size_t)b * score_stride;
    const int* ci_b = cand_idxs ? (cand_idxs + (size_t)b * cand_cap) : nullptr;
    int* out_b = out_idxs + (size_t)b * out_stride;

    unsigned int k = (topk < comp_len) ? topk : comp_len;
    if (k < pad_to) {
        for (unsigned int i = k + tid; i < pad_to; i += 512u) {
            out_b[i] = -1;
        }
    }
    if (comp_len == 0u || topk == 0u) return;

    float neg_inf = -__int_as_float(0x7f800000);
    unsigned int neg_inf_key = ds_f32_to_ordered_u32(neg_inf);

    if (k >= comp_len) {
        for (unsigned int i = tid; i < comp_len; i += 512u) {
            float v = __ldg(&sc_b[i]);
            int src_slot = ci_b ? ci_b[i] : (int)i;
            out_b[i] = (v > neg_inf && src_slot >= 0) ? (src_slot + (int)offset) : -1;
        }
        return;
    }

    // Pass 1: 11-bit MSB histogram (`bin = ordered_u32 >> 21`, 2048 bins).
    for (unsigned int i = tid; i < 2048u; i += 512u) hist[i] = 0u;
    __syncthreads();

    bool sc_aligned = (((uintptr_t)sc_b) & 15u) == 0u;
    unsigned int sc_vec = sc_aligned ? (comp_len >> 2) : 0u;
    const float4* sc4 = reinterpret_cast<const float4*>(sc_b);
    for (unsigned int v = tid; v < sc_vec; v += 512u) {
        float4 f = __ldg(&sc4[v]);
        unsigned int active = __activemask();
        unsigned int b0 = ds_f32_to_ordered_u32(f.x) >> 21;
        unsigned int m0 = __match_any_sync(active, b0);
        if (lane == (unsigned int)(__ffs(m0) - 1)) atomicAdd(&hist[b0], __popc(m0));
        unsigned int b1 = ds_f32_to_ordered_u32(f.y) >> 21;
        unsigned int m1 = __match_any_sync(active, b1);
        if (lane == (unsigned int)(__ffs(m1) - 1)) atomicAdd(&hist[b1], __popc(m1));
        unsigned int b2 = ds_f32_to_ordered_u32(f.z) >> 21;
        unsigned int m2 = __match_any_sync(active, b2);
        if (lane == (unsigned int)(__ffs(m2) - 1)) atomicAdd(&hist[b2], __popc(m2));
        unsigned int b3 = ds_f32_to_ordered_u32(f.w) >> 21;
        unsigned int m3 = __match_any_sync(active, b3);
        if (lane == (unsigned int)(__ffs(m3) - 1)) atomicAdd(&hist[b3], __popc(m3));
    }
    for (unsigned int i = (sc_vec << 2) + tid; i < comp_len; i += 512u) {
        unsigned int active = __activemask();
        unsigned int bi = ds_f32_to_ordered_u32(__ldg(&sc_b[i])) >> 21;
        unsigned int mi = __match_any_sync(active, bi);
        if (lane == (unsigned int)(__ffs(mi) - 1)) atomicAdd(&hist[bi], __popc(mi));
    }
    __syncthreads();

    // Parallel 16-warp chunk sum to locate the exact threshold bin in `0..2047`.
    unsigned int wsum = 0u;
    unsigned int wbase = warp * 128u;
    for (unsigned int off = lane; off < 128u; off += 32u) wsum += hist[wbase + off];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
    if (lane == 0u) warp_totals[warp] = wsum;
    __syncthreads();
    if (tid == 0u) {
        unsigned int rem = k;
        unsigned int gt = 0u;
        int chunk = 0;
        for (int w = 15; w >= 0; --w) {
            unsigned int c = warp_totals[w];
            if (rem <= c) {
                chunk = w;
                break;
            }
            rem -= c;
            gt += c;
        }
        unsigned int chosen = 0u;
        for (int bi = chunk * 128 + 127; bi >= chunk * 128; --bi) {
            unsigned int c = hist[bi];
            if (rem <= c) {
                chosen = (unsigned int)bi;
                break;
            }
            rem -= c;
            gt += c;
        }
        sh_bin = chosen;
        sh_gt_count = gt;
        sh_eq_count = hist[chosen];
        sh_need = rem;
        sh_prefix = chosen << 21;
        sh_rem_k = rem;
    }
    __syncthreads();

    unsigned int thresh_bin = sh_bin;
    unsigned int gt_count = sh_gt_count;
    unsigned int eq_count = sh_eq_count;
    unsigned int need = sh_need;

    if (eq_count <= 2048u && k <= 1024u) {
        // Fast 2-pass path: collect `gt_idxs` (`bin > thresh_bin`) and `(eq_keys, eq_idxs)`
        // (`bin == thresh_bin`) in exact ascending index order in ONE vectorized sweep over `scores`.
        unsigned int gt_so_far = 0u;
        unsigned int eq_so_far = 0u;
        unsigned int vec_elems = sc_vec << 2;
        for (unsigned int base = 0u; base < vec_elems; base += 2048u) {
            unsigned int v = (base >> 2) + tid;
            bool valid = (v < sc_vec);
            float4 f = valid ? __ldg(&sc4[v]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            unsigned int k0 = valid ? ds_f32_to_ordered_u32(f.x) : 0u;
            unsigned int k1 = valid ? ds_f32_to_ordered_u32(f.y) : 0u;
            unsigned int k2 = valid ? ds_f32_to_ordered_u32(f.z) : 0u;
            unsigned int k3 = valid ? ds_f32_to_ordered_u32(f.w) : 0u;
            unsigned int b0 = k0 >> 21;
            unsigned int b1 = k1 >> 21;
            unsigned int b2 = k2 >> 21;
            unsigned int b3 = k3 >> 21;
            unsigned int g0 = (valid && b0 > thresh_bin) ? 1u : 0u;
            unsigned int g1 = (valid && b1 > thresh_bin) ? 1u : 0u;
            unsigned int g2 = (valid && b2 > thresh_bin) ? 1u : 0u;
            unsigned int g3 = (valid && b3 > thresh_bin) ? 1u : 0u;
            unsigned int e0 = (valid && b0 == thresh_bin) ? 1u : 0u;
            unsigned int e1 = (valid && b1 == thresh_bin) ? 1u : 0u;
            unsigned int e2 = (valid && b2 == thresh_bin) ? 1u : 0u;
            unsigned int e3 = (valid && b3 == thresh_bin) ? 1u : 0u;
            unsigned int my_gt = g0 + g1 + g2 + g3;
            unsigned int my_eq = e0 + e1 + e2 + e3;
            if (!__syncthreads_or(my_gt | my_eq)) continue;
            unsigned int i0 = v << 2;
            if (__syncthreads_or(my_gt)) {
                unsigned int dst = gt_so_far + ds_block512_excl_scan_sum_u32(my_gt, tid, warp_totals, &sh_total);
                gt_so_far += sh_total;
                if (g0) gt_idxs[dst++] = i0;
                if (g1) gt_idxs[dst++] = i0 + 1u;
                if (g2) gt_idxs[dst++] = i0 + 2u;
                if (g3) gt_idxs[dst++] = i0 + 3u;
            }
            if (__syncthreads_or(my_eq)) {
                unsigned int dst = eq_so_far + ds_block512_excl_scan_sum_u32(my_eq, tid, warp_totals, &sh_total);
                eq_so_far += sh_total;
                if (e0) { eq_keys[dst] = k0; eq_idxs[dst] = i0; dst++; }
                if (e1) { eq_keys[dst] = k1; eq_idxs[dst] = i0 + 1u; dst++; }
                if (e2) { eq_keys[dst] = k2; eq_idxs[dst] = i0 + 2u; dst++; }
                if (e3) { eq_keys[dst] = k3; eq_idxs[dst] = i0 + 3u; dst++; }
            }
            __syncthreads();
        }
        for (unsigned int base = vec_elems; base < comp_len; base += 512u) {
            unsigned int i = base + tid;
            bool valid = (i < comp_len);
            unsigned int key = valid ? ds_f32_to_ordered_u32(__ldg(&sc_b[i])) : 0u;
            unsigned int bi = key >> 21;
            unsigned int is_gt = (valid && bi > thresh_bin) ? 1u : 0u;
            unsigned int is_eq = (valid && bi == thresh_bin) ? 1u : 0u;
            if (!__syncthreads_or(is_gt | is_eq)) continue;
            if (__syncthreads_or(is_gt)) {
                unsigned int dst = gt_so_far + ds_block512_excl_scan_u32(is_gt, tid, warp_totals, &sh_total);
                gt_so_far += sh_total;
                if (is_gt) gt_idxs[dst] = i;
            }
            if (__syncthreads_or(is_eq)) {
                unsigned int dst = eq_so_far + ds_block512_excl_scan_u32(is_eq, tid, warp_totals, &sh_total);
                eq_so_far += sh_total;
                if (is_eq) { eq_keys[dst] = key; eq_idxs[dst] = i; }
            }
            __syncthreads();
        }

        // Resolve the `need` winners out of `eq_count <= 2048` entirely in SMEM -> store in `hist[0..need]`.
        if (need == eq_count) {
            for (unsigned int p = tid; p < need; p += 512u) hist[p] = eq_idxs[p];
            __syncthreads();
        } else {
            // Sub-pass A: middle 11 bits (`(key >> 10) & 0x7ff`).
            for (unsigned int i = tid; i < 2048u; i += 512u) hist[i] = 0u;
            __syncthreads();
            for (unsigned int p = tid; p < eq_count; p += 512u) {
                ds_warp_hist_add(hist, (eq_keys[p] >> 10) & 0x7ffu, lane, true);
            }
            __syncthreads();
            unsigned int s_mid = 0u;
            for (unsigned int off = lane; off < 128u; off += 32u) s_mid += hist[wbase + off];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s_mid += __shfl_xor_sync(0xffffffffu, s_mid, off);
            if (lane == 0u) warp_totals[warp] = s_mid;
            __syncthreads();
            if (tid == 0u) {
                unsigned int rem = need;
                int chunk = 0;
                for (int w = 15; w >= 0; --w) {
                    unsigned int c = warp_totals[w];
                    if (rem <= c) { chunk = w; break; }
                    rem -= c;
                }
                unsigned int chosen = 0u;
                for (int bi = chunk * 128 + 127; bi >= chunk * 128; --bi) {
                    unsigned int c = hist[bi];
                    if (rem <= c) { chosen = (unsigned int)bi; break; }
                    rem -= c;
                }
                sh_prefix = (thresh_bin << 21) | (chosen << 10);
                sh_rem_k = rem;
            }
            __syncthreads();

            // Sub-pass B: low 10 bits (`key & 0x3ff`).
            unsigned int prefix_22 = sh_prefix;
            for (unsigned int i = tid; i < 1024u; i += 512u) hist[i] = 0u;
            __syncthreads();
            for (unsigned int p = tid; p < eq_count; p += 512u) {
                unsigned int key = eq_keys[p];
                ds_warp_hist_add(hist, key & 0x3ffu, lane, (key & 0xfffffc00u) == prefix_22);
            }
            __syncthreads();
            unsigned int s_lo = 0u;
            unsigned int lbase = warp * 64u;
            for (unsigned int off = lane; off < 64u; off += 32u) s_lo += hist[lbase + off];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
            if (lane == 0u) warp_totals[warp] = s_lo;
            __syncthreads();
            if (tid == 0u) {
                unsigned int rem = sh_rem_k;
                int chunk = 0;
                for (int w = 15; w >= 0; --w) {
                    unsigned int c = warp_totals[w];
                    if (rem <= c) { chunk = w; break; }
                    rem -= c;
                }
                unsigned int chosen = 0u;
                for (int bi = chunk * 64 + 63; bi >= chunk * 64; --bi) {
                    unsigned int c = hist[bi];
                    if (rem <= c) { chosen = (unsigned int)bi; break; }
                    rem -= c;
                }
                sh_prefix = prefix_22 | chosen;
                sh_rem_k = rem;
            }
            __syncthreads();

            unsigned int threshold = sh_prefix;
            unsigned int eq_budget = sh_rem_k;
            unsigned int tie_so_far = 0u;
            unsigned int kept_so_far = 0u;
            for (unsigned int base = 0u; base < eq_count; base += 512u) {
                unsigned int p = base + tid;
                unsigned int key = (p < eq_count) ? eq_keys[p] : 0u;
                unsigned int is_gt = (p < eq_count && key > threshold) ? 1u : 0u;
                unsigned int is_eq = (p < eq_count && key == threshold) ? 1u : 0u;
                unsigned int tie_rank = tie_so_far;
                if (__syncthreads_or(is_eq)) {
                    tie_rank = tie_so_far + ds_block512_excl_scan_u32(is_eq, tid, warp_totals, &sh_total);
                    tie_so_far += sh_total;
                }
                unsigned int take = (is_gt || (is_eq && tie_rank < eq_budget)) ? 1u : 0u;
                if (__syncthreads_or(take)) {
                    unsigned int dst = kept_so_far + ds_block512_excl_scan_u32(take, tid, warp_totals, &sh_total);
                    kept_so_far += sh_total;
                    if (take) hist[dst] = eq_idxs[p];
                }
                __syncthreads();
            }
        }

        // Exact ascending merge of disjoint sorted `gt_idxs[0..gt_count]` and `hist[0..need]` into `out_b[0..k]`.
        for (unsigned int p = tid; p < gt_count; p += 512u) {
            unsigned int idx = gt_idxs[p];
            unsigned int lo = 0u, hi = need;
            while (lo < hi) {
                unsigned int mid = (lo + hi) >> 1;
                if (hist[mid] < idx) lo = mid + 1u; else hi = mid;
            }
            unsigned int out_pos = p + lo;
            unsigned int key = ds_f32_to_ordered_u32(__ldg(&sc_b[idx]));
            int src_slot = ci_b ? ci_b[idx] : (int)idx;
            out_b[out_pos] = (key > neg_inf_key && src_slot >= 0) ? (src_slot + (int)offset) : -1;
        }
        for (unsigned int p = tid; p < need; p += 512u) {
            unsigned int idx = hist[p];
            unsigned int lo = 0u, hi = gt_count;
            while (lo < hi) {
                unsigned int mid = (lo + hi) >> 1;
                if (gt_idxs[mid] < idx) lo = mid + 1u; else hi = mid;
            }
            unsigned int out_pos = p + lo;
            unsigned int key = ds_f32_to_ordered_u32(__ldg(&sc_b[idx]));
            int src_slot = ci_b ? ci_b[idx] : (int)idx;
            out_b[out_pos] = (key > neg_inf_key && src_slot >= 0) ? (src_slot + (int)offset) : -1;
        }
        return;
    }

    // Fallback path (`eq_count > 2048` or `k > 1024`): finish the remaining 21 bits in 2 passes (11 + 10 bits).
    {
        unsigned int prefix_mask = 0xffe00000u;
        const int shifts[2] = { 10, 0 };
        const unsigned int bin_counts[2] = { 2048u, 1024u };
        const unsigned int masks[2] = { 0x7ffu, 0x3ffu };
        for (int pass = 0; pass < 2; ++pass) {
            int shift = shifts[pass];
            unsigned int nbins = bin_counts[pass];
            unsigned int bmask = masks[pass];
            for (unsigned int i = tid; i < nbins; i += 512u) hist[i] = 0u;
            __syncthreads();
            unsigned int cur_prefix = sh_prefix;
            for (unsigned int v = tid; v < sc_vec; v += 512u) {
                float4 f = __ldg(&sc4[v]);
                unsigned int k0 = ds_f32_to_ordered_u32(f.x);
                unsigned int k1 = ds_f32_to_ordered_u32(f.y);
                unsigned int k2 = ds_f32_to_ordered_u32(f.z);
                unsigned int k3 = ds_f32_to_ordered_u32(f.w);
                ds_warp_hist_add(hist, (k0 >> shift) & bmask, lane, (k0 & prefix_mask) == cur_prefix);
                ds_warp_hist_add(hist, (k1 >> shift) & bmask, lane, (k1 & prefix_mask) == cur_prefix);
                ds_warp_hist_add(hist, (k2 >> shift) & bmask, lane, (k2 & prefix_mask) == cur_prefix);
                ds_warp_hist_add(hist, (k3 >> shift) & bmask, lane, (k3 & prefix_mask) == cur_prefix);
            }
            for (unsigned int i = (sc_vec << 2) + tid; i < comp_len; i += 512u) {
                unsigned int key = ds_f32_to_ordered_u32(__ldg(&sc_b[i]));
                ds_warp_hist_add(hist, (key >> shift) & bmask, lane, (key & prefix_mask) == cur_prefix);
            }
            __syncthreads();
            unsigned int per_w = nbins >> 4;
            unsigned int ws = 0u;
            unsigned int wb = warp * per_w;
            for (unsigned int off = lane; off < per_w; off += 32u) ws += hist[wb + off];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, off);
            if (lane == 0u) warp_totals[warp] = ws;
            __syncthreads();
            if (tid == 0u) {
                unsigned int rem = sh_rem_k;
                int chunk = 0;
                for (int w = 15; w >= 0; --w) {
                    unsigned int c = warp_totals[w];
                    if (rem <= c) { chunk = w; break; }
                    rem -= c;
                }
                unsigned int chosen = 0u;
                for (int bi = (int)((chunk + 1) * (int)per_w) - 1; bi >= chunk * (int)per_w; --bi) {
                    unsigned int c = hist[bi];
                    if (rem <= c) { chosen = (unsigned int)bi; break; }
                    rem -= c;
                }
                sh_prefix = cur_prefix | (chosen << shift);
                sh_rem_k = rem;
            }
            prefix_mask |= (bmask << shift);
            __syncthreads();
        }
    }
    unsigned int threshold = sh_prefix;
    unsigned int eq_budget = sh_rem_k;

    unsigned int eq_so_far = 0u;
    unsigned int out_so_far = 0u;
    for (unsigned int base = 0u; base < comp_len; base += 512u) {
        unsigned int i = base + tid;
        unsigned int key = (i < comp_len) ? ds_f32_to_ordered_u32(__ldg(&sc_b[i])) : 0u;
        unsigned int is_gt = (i < comp_len && key > threshold) ? 1u : 0u;
        unsigned int is_eq = (i < comp_len && key == threshold) ? 1u : 0u;
        if (!__syncthreads_or(is_gt | is_eq)) continue;

        unsigned int eq_rank = eq_so_far;
        if (__syncthreads_or(is_eq)) {
            eq_rank = eq_so_far + ds_block512_excl_scan_u32(is_eq, tid, warp_totals, &sh_total);
            eq_so_far += sh_total;
        }

        unsigned int take = (is_gt || (is_eq && eq_rank < eq_budget)) ? 1u : 0u;
        if (__syncthreads_or(take)) {
            unsigned int out_pos = out_so_far + ds_block512_excl_scan_u32(take, tid, warp_totals, &sh_total);
            out_so_far += sh_total;
            if (take) {
                int src_slot = ci_b ? ci_b[i] : (int)i;
                out_b[out_pos] = (key > neg_inf_key && src_slot >= 0) ? (src_slot + (int)offset) : -1;
            }
        }
        __syncthreads();
    }
}

// Sharded MXFP4 Tensor Core indexer scoring over `[k_start, min(comp_b, k_end))`, writing scores
// densely into `scores[b, 0 .. local_len]` so each rank scans only its `1 / world_size` slice.
// Grid: `((local_max + 127) / 128, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_indexer_scores_mxf4_tc_shard(
    const unsigned char* __restrict__ iq_mxf4,
    const unsigned char* __restrict__ ik_mxf4,
    const float* __restrict__ iw,
    float* __restrict__ scores,
    unsigned int ih,
    unsigned int sub,
    unsigned int score_stride,
    unsigned int pos0,
    unsigned int ratio,
    unsigned int k_start,
    unsigned int k_end
) {
    __shared__ unsigned int smem_q[4][32 * 20];
    __shared__ unsigned int smem_qs[4][32];
    __shared__ float smem_w[4][32];
    __shared__ float smem_sum[4][4][2][32];

    unsigned int max_comp = (pos0 + sub) / ratio;
    unsigned int eff_max = (max_comp < k_end) ? max_comp : k_end;
    unsigned int local_max = (eff_max > k_start) ? (eff_max - k_start) : 0u;
    if (blockIdx.x * 128u >= local_max) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int warp_k = warp & 3u;
    unsigned int warp_h = warp >> 2;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    unsigned int local_base = blockIdx.x * 128u + warp_k * 32u;
    unsigned int key_base = k_start + local_base;
    unsigned int kb0[4], kb1[4], kb2[4], kb3[4], ksf[4];
    #pragma unroll
    for (unsigned int kt = 0u; kt < 4u; ++kt) {
        unsigned int k_idx = key_base + kt * 8u + g;
        const unsigned char* kp = (k_idx < eff_max) ? (ik_mxf4 + (size_t)k_idx * 80u) : nullptr;
        const unsigned int* ku = reinterpret_cast<const unsigned int*>(kp);
        kb0[kt] = kp ? __ldg(&ku[t]) : 0u;
        kb1[kt] = kp ? __ldg(&ku[4u + t]) : 0u;
        kb2[kt] = kp ? __ldg(&ku[8u + t]) : 0u;
        kb3[kt] = kp ? __ldg(&ku[12u + t]) : 0u;
        ksf[kt] = kp ? __ldg(reinterpret_cast<const unsigned int*>(kp + 64u)) : 0x7f7f7f7fu;
    }

    unsigned int h0 = warp_h * 16u + g;
    unsigned int h1 = h0 + 8u;
    unsigned int col0 = t << 1;
    unsigned int col1 = col0 + 1u;

    for (unsigned int b0 = 0u; b0 < sub; b0 += 4u) {
        unsigned int grp_n = (b0 + 4u <= sub) ? 4u : (sub - b0);
        #pragma unroll
        for (unsigned int step = 0u; step < 2u; ++step) {
            unsigned int u = tid + step * 256u;
            unsigned int p = u >> 7;
            unsigned int rem = u & 127u;
            unsigned int row = rem >> 2;
            unsigned int vcol = rem & 3u;
            if (p < grp_n) {
                uint4 v = (row < ih)
                    ? __ldg(reinterpret_cast<const uint4*>(iq_mxf4 + ((size_t)(b0 + p) * ih + row) * 80u) + vcol)
                    : make_uint4(0u, 0u, 0u, 0u);
                unsigned int dst = row * 20u + (vcol << 2);
                smem_q[p][dst]      = v.x;
                smem_q[p][dst + 1u] = v.y;
                smem_q[p][dst + 2u] = v.z;
                smem_q[p][dst + 3u] = v.w;
            }
        }
        if (tid < grp_n * 32u) {
            unsigned int p = tid >> 5;
            unsigned int row = tid & 31u;
            smem_qs[p][row] = (row < ih)
                ? __ldg(reinterpret_cast<const unsigned int*>(iq_mxf4 + ((size_t)(b0 + p) * ih + row) * 80u + 64u))
                : 0x7f7f7f7fu;
            smem_w[p][row] = (row < ih) ? __ldg(&iw[(size_t)(b0 + p) * ih + row]) : 0.0f;
        }
        __syncthreads();

        for (unsigned int p = 0u; p < grp_n; ++p) {
            const unsigned int* q0 = &smem_q[p][h0 * 20u];
            const unsigned int* q1 = &smem_q[p][h1 * 20u];
            unsigned int a0 = q0[t],      a1 = q1[t],      a2 = q0[4u + t],  a3 = q1[4u + t];
            unsigned int a4 = q0[8u + t], a5 = q1[8u + t], a6 = q0[12u + t], a7 = q1[12u + t];
            unsigned int sfa = (t & 1u) ? smem_qs[p][h1] : smem_qs[p][h0];
            float w0 = smem_w[p][h0];
            float w1 = smem_w[p][h1];
            #pragma unroll
            for (unsigned int kt = 0u; kt < 4u; ++kt) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                ds_mma_mxf4_m16n8k64<0>(d0, d1, d2, d3, a0, a1, a2, a3, kb0[kt], kb1[kt], sfa, ksf[kt]);
                ds_mma_mxf4_m16n8k64<2>(d0, d1, d2, d3, a4, a5, a6, a7, kb2[kt], kb3[kt], sfa, ksf[kt]);
                float s_c0 = fmaxf(d0, 0.0f) * w0 + fmaxf(d2, 0.0f) * w1;
                float s_c1 = fmaxf(d1, 0.0f) * w0 + fmaxf(d3, 0.0f) * w1;
                s_c0 += __shfl_xor_sync(0xffffffffu, s_c0, 16);
                s_c1 += __shfl_xor_sync(0xffffffffu, s_c1, 16);
                s_c0 += __shfl_xor_sync(0xffffffffu, s_c0, 8);
                s_c1 += __shfl_xor_sync(0xffffffffu, s_c1, 8);
                s_c0 += __shfl_xor_sync(0xffffffffu, s_c0, 4);
                s_c1 += __shfl_xor_sync(0xffffffffu, s_c1, 4);
                if (g == 0u) {
                    smem_sum[p][warp_k][warp_h][kt * 8u + col0] = s_c0;
                    smem_sum[p][warp_k][warp_h][kt * 8u + col1] = s_c1;
                }
            }
        }
        __syncthreads();
        if (warp_h == 0u) {
            unsigned int local_col = local_base + lane;
            unsigned int key_abs = key_base + lane;
            for (unsigned int p = 0u; p < grp_n; ++p) {
                unsigned int b = b0 + p;
                unsigned int comp_b = (pos0 + b + 1u) / ratio;
                unsigned int eff_b = (comp_b < k_end) ? comp_b : k_end;
                if (key_abs < eff_b) {
                    scores[(size_t)b * score_stride + local_col] =
                        smem_sum[p][warp_k][0][lane] + smem_sum[p][warp_k][1][lane];
                }
            }
        }
        if (b0 + 4u < sub) __syncthreads();
    }
}

// Sharded BF16 Tensor Core indexer scoring over `[k_start, min(comp_b, k_end))`.
// Grid: `((local_max + 63) / 64, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_indexer_scores_bf16_tc_shard(
    const unsigned short* __restrict__ iq_bf16,
    const unsigned short* __restrict__ ik_bf16,
    const float* __restrict__ iw,
    float* __restrict__ scores,
    unsigned int ih,
    unsigned int idim,
    unsigned int sub,
    unsigned int score_stride,
    unsigned int pos0,
    unsigned int ratio,
    unsigned int k_start,
    unsigned int k_end
) {
    __shared__ unsigned int smem_q[2][32 * 68];
    __shared__ float smem_w[2][32];
    __shared__ float smem_sum[2][4][2][16];
    unsigned int max_comp = (pos0 + sub) / ratio;
    unsigned int eff_max = (max_comp < k_end) ? max_comp : k_end;
    unsigned int local_max = (eff_max > k_start) ? (eff_max - k_start) : 0u;
    if (blockIdx.x * 64u >= local_max) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int warp_k = warp & 3u;
    unsigned int warp_h = warp >> 2;
    unsigned int g = lane >> 2;
    unsigned int lane_col = lane & 3u;
    unsigned int k_p = lane_col << 1;

    unsigned int local_base = blockIdx.x * 64u + warp_k * 16u;
    unsigned int key_base = k_start + local_base;
    unsigned int k0_idx = key_base + g;
    unsigned int k1_idx = key_base + 8u + g;
    const unsigned short* k0_ptr = (k0_idx < eff_max) ? (ik_bf16 + (size_t)k0_idx * idim) : nullptr;
    const unsigned short* k1_ptr = (k1_idx < eff_max) ? (ik_bf16 + (size_t)k1_idx * idim) : nullptr;

    unsigned int kb0_0[8], kb1_0[8], kb0_1[8], kb1_1[8];
    #pragma unroll
    for (unsigned int kt = 0u; kt < 8u; ++kt) {
        unsigned int off = kt * 16u + k_p;
        kb0_0[kt] = k0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k0_ptr + off)) : 0u;
        kb1_0[kt] = k0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k0_ptr + off + 8u)) : 0u;
        kb0_1[kt] = k1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k1_ptr + off)) : 0u;
        kb1_1[kt] = k1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(k1_ptr + off + 8u)) : 0u;
    }

    unsigned int h0 = warp_h * 16u + g;
    unsigned int h1 = h0 + 8u;
    unsigned int col0 = lane_col << 1;
    unsigned int col1 = col0 + 1u;

    for (unsigned int b0 = 0u; b0 < sub; b0 += 2u) {
        unsigned int pair_n = (b0 + 1u < sub) ? 2u : 1u;
        for (unsigned int p = 0u; p < pair_n; ++p) {
            unsigned int b = b0 + p;
            const unsigned short* q_base = iq_bf16 + (size_t)b * ih * idim;
            #pragma unroll
            for (unsigned int step = 0u; step < 2u; ++step) {
                unsigned int u = tid + step * 256u;
                unsigned int row = u >> 4;
                unsigned int vcol = u & 15u;
                uint4 v = (row < ih)
                    ? __ldg(reinterpret_cast<const uint4*>(q_base + (size_t)row * idim) + vcol)
                    : make_uint4(0u, 0u, 0u, 0u);
                unsigned int dst = row * 68u + (vcol << 2);
                smem_q[p][dst]      = v.x;
                smem_q[p][dst + 1u] = v.y;
                smem_q[p][dst + 2u] = v.z;
                smem_q[p][dst + 3u] = v.w;
            }
            if (tid < 32u) {
                smem_w[p][tid] = (tid < ih) ? __ldg(&iw[(size_t)b * ih + tid]) : 0.0f;
            }
        }
        __syncthreads();

        for (unsigned int p = 0u; p < pair_n; ++p) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            const unsigned int* q0_s = &smem_q[p][h0 * 68u + lane_col];
            const unsigned int* q1_s = &smem_q[p][h1 * 68u + lane_col];
            #pragma unroll
            for (unsigned int kt = 0u; kt < 8u; ++kt) {
                unsigned int off = kt * 8u;
                unsigned int a0 = q0_s[off];
                unsigned int a2 = q0_s[off + 4u];
                unsigned int a1 = q1_s[off];
                unsigned int a3 = q1_s[off + 4u];
                ds_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, kb0_0[kt], kb1_0[kt]);
                ds_mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, kb0_1[kt], kb1_1[kt]);
            }
            float w0 = smem_w[p][h0];
            float w1 = smem_w[p][h1];
            float s0_c0 = fmaxf(d0, 0.0f) * w0 + fmaxf(d2, 0.0f) * w1;
            float s0_c1 = fmaxf(d1, 0.0f) * w0 + fmaxf(d3, 0.0f) * w1;
            float s1_c0 = fmaxf(e0, 0.0f) * w0 + fmaxf(e2, 0.0f) * w1;
            float s1_c1 = fmaxf(e1, 0.0f) * w0 + fmaxf(e3, 0.0f) * w1;
            s0_c0 += __shfl_xor_sync(0xffffffffu, s0_c0, 16);
            s0_c1 += __shfl_xor_sync(0xffffffffu, s0_c1, 16);
            s1_c0 += __shfl_xor_sync(0xffffffffu, s1_c0, 16);
            s1_c1 += __shfl_xor_sync(0xffffffffu, s1_c1, 16);
            s0_c0 += __shfl_xor_sync(0xffffffffu, s0_c0, 8);
            s0_c1 += __shfl_xor_sync(0xffffffffu, s0_c1, 8);
            s1_c0 += __shfl_xor_sync(0xffffffffu, s1_c0, 8);
            s1_c1 += __shfl_xor_sync(0xffffffffu, s1_c1, 8);
            s0_c0 += __shfl_xor_sync(0xffffffffu, s0_c0, 4);
            s0_c1 += __shfl_xor_sync(0xffffffffu, s0_c1, 4);
            s1_c0 += __shfl_xor_sync(0xffffffffu, s1_c0, 4);
            s1_c1 += __shfl_xor_sync(0xffffffffu, s1_c1, 4);
            if (g == 0u) {
                smem_sum[p][warp_k][warp_h][col0]      = s0_c0;
                smem_sum[p][warp_k][warp_h][col1]      = s0_c1;
                smem_sum[p][warp_k][warp_h][8u + col0] = s1_c0;
                smem_sum[p][warp_k][warp_h][8u + col1] = s1_c1;
            }
        }
        __syncthreads();
        if (warp_h == 0u && lane < 16u) {
            unsigned int local_col = local_base + lane;
            unsigned int key_abs = key_base + lane;
            for (unsigned int p = 0u; p < pair_n; ++p) {
                unsigned int b = b0 + p;
                unsigned int comp_b = (pos0 + b + 1u) / ratio;
                unsigned int eff_b = (comp_b < k_end) ? comp_b : k_end;
                if (key_abs < eff_b) {
                    scores[(size_t)b * score_stride + local_col] =
                        smem_sum[p][warp_k][0][lane] + smem_sum[p][warp_k][1][lane];
                }
            }
        }
        if (b0 + 2u < sub) __syncthreads();
    }
}

// Sharded scalar BF16 indexer scoring over `[k_start, min(comp_b, k_end))`.
// Grid: `((local_max + 7) / 8, sub, 1)`, Block: `(32, 8, 1)`.
extern "C" __global__ void ds_indexer_scores_bf16_batch_shard(
    const unsigned short* __restrict__ iq_bf16,
    const unsigned short* __restrict__ ik_bf16,
    const float* __restrict__ iw,
    float* __restrict__ scores,
    unsigned int ih,
    unsigned int idim,
    unsigned int score_stride,
    unsigned int pos0,
    unsigned int ratio,
    unsigned int k_start,
    unsigned int k_end
) {
    unsigned int b = blockIdx.y;
    unsigned int comp_b = (pos0 + b + 1u) / ratio;
    unsigned int eff_b = (comp_b < k_end) ? comp_b : k_end;
    unsigned int local_len = (eff_b > k_start) ? (eff_b - k_start) : 0u;
    unsigned int warp = threadIdx.y;
    unsigned int lane = threadIdx.x;
    unsigned int idx = blockIdx.x * 8u + warp;
    if (idx >= local_len) return;

    unsigned int slot = k_start + idx;
    const unsigned short* k_row = ik_bf16 + (size_t)slot * idim;
    const unsigned short* q_base = iq_bf16 + (size_t)b * ih * idim;
    const float* iw_b = iw + (size_t)b * ih;
    float total = 0.0f;
    for (unsigned int h = 0u; h < ih; ++h) {
        const unsigned short* q_row = q_base + (size_t)h * idim;
        float dot = 0.0f;
        for (unsigned int d = lane; d < idim; d += 32u) {
            float qv = ds_bf16_to_f32(__ldg(&q_row[d]));
            float kv = ds_bf16_to_f32(__ldg(&k_row[d]));
            dot = fmaf(qv, kv, dot);
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (lane == 0u && dot > 0.0f) {
            total = fmaf(dot, __ldg(&iw_b[h]), total);
        }
    }
    if (lane == 0u) scores[(size_t)b * score_stride + idx] = total;
}

// Local sharded candidate-block selection emitting `[sub, topk_blocks, 2]` `(score_bits, global_blk)`
// pairs over this rank's block-aligned shard `[k_start, min(comp_b, k_end))`. Pins the newest global
// block `(comp_b - 1) / block_size` to `+INF` on the rank that owns it.
// Grid: `(sub, 1, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ void ds_select_cand_block_pairs_shard_batch(
    const float* __restrict__ scores,
    float* __restrict__ block_scores,
    unsigned int* __restrict__ out_pairs,
    unsigned int score_stride,
    unsigned int block_stride,
    unsigned int pos0,
    unsigned int ratio,
    unsigned int topk_blocks,
    unsigned int block_size,
    unsigned int k_start,
    unsigned int k_end
) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int warp_totals[16];
    __shared__ unsigned int sh_prefix;
    __shared__ unsigned int sh_rem_k;
    __shared__ unsigned int sh_total;

    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int comp_len = (pos0 + b + 1u) / ratio;
    unsigned int* out_b = out_pairs + (size_t)b * topk_blocks * 2u;
    unsigned int neg_inf_bits = 0xff800000u;

    unsigned int eff_end = (comp_len < k_end) ? comp_len : k_end;
    unsigned int local_len = (eff_end > k_start) ? (eff_end - k_start) : 0u;
    unsigned int global_num_blocks = (block_size > 0u && comp_len > 0u) ? ((comp_len + block_size - 1u) / block_size) : 0u;
    unsigned int blk_start = (block_size > 0u) ? (k_start / block_size) : 0u;
    unsigned int blk_end = (block_size > 0u && eff_end > 0u) ? ((eff_end + block_size - 1u) / block_size) : 0u;
    unsigned int local_num_blocks = (blk_end > blk_start) ? (blk_end - blk_start) : 0u;
    unsigned int k = (topk_blocks < local_num_blocks) ? topk_blocks : local_num_blocks;

    for (unsigned int i = k + tid; i < topk_blocks; i += 512u) {
        out_b[i * 2u] = neg_inf_bits;
        out_b[i * 2u + 1u] = 0xffffffffu;
    }
    if (local_num_blocks == 0u || topk_blocks == 0u || block_size == 0u) return;

    const float* sc_b = scores + (size_t)b * score_stride;
    float* bs_b = block_scores + (size_t)b * block_stride;
    float neg_inf = -__int_as_float(0x7f800000);
    float pos_inf = __int_as_float(0x7f800000);
    bool sc_aligned = (((uintptr_t)sc_b) & 15u) == 0u;
    const float4* sc4 = reinterpret_cast<const float4*>(sc_b);

    for (unsigned int lb = tid; lb < local_num_blocks; lb += 512u) {
        unsigned int gblk = blk_start + lb;
        if (gblk == global_num_blocks - 1u) {
            bs_b[lb] = pos_inf;
        } else if (block_size == 8u && sc_aligned && (lb + 1u) * 8u <= local_len) {
            float4 a = __ldg(&sc4[lb * 2u]);
            float4 c = __ldg(&sc4[lb * 2u + 1u]);
            float mx = neg_inf;
            if (a.x > mx) mx = a.x;
            if (a.y > mx) mx = a.y;
            if (a.z > mx) mx = a.z;
            if (a.w > mx) mx = a.w;
            if (c.x > mx) mx = c.x;
            if (c.y > mx) mx = c.y;
            if (c.z > mx) mx = c.z;
            if (c.w > mx) mx = c.w;
            bs_b[lb] = mx;
        } else {
            unsigned int start = lb * block_size;
            unsigned int end = start + block_size;
            if (end > local_len) end = local_len;
            float mx = neg_inf;
            for (unsigned int i = start; i < end; ++i) {
                float v = __ldg(&sc_b[i]);
                if (v > mx) mx = v;
            }
            bs_b[lb] = mx;
        }
    }
    __syncthreads();

    if (k >= local_num_blocks) {
        for (unsigned int lb = tid; lb < local_num_blocks; lb += 512u) {
            out_b[lb * 2u] = __float_as_uint(bs_b[lb]);
            out_b[lb * 2u + 1u] = blk_start + lb;
        }
        return;
    }

    if (tid == 0u) {
        sh_prefix = 0u;
        sh_rem_k = k;
    }
    __syncthreads();
    unsigned int prefix_mask = 0u;
    bool bs_aligned = (((uintptr_t)bs_b) & 15u) == 0u;
    unsigned int bs_vec = bs_aligned ? (local_num_blocks >> 2) : 0u;
    const float4* bs4 = reinterpret_cast<const float4*>(bs_b);
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256u) hist[tid] = 0u;
        __syncthreads();
        unsigned int cur_prefix = sh_prefix;
        for (unsigned int v = tid; v < bs_vec; v += 512u) {
            float4 f = __ldg(&bs4[v]);
            unsigned int k0 = ds_f32_to_ordered_u32(f.x);
            unsigned int k1 = ds_f32_to_ordered_u32(f.y);
            unsigned int k2 = ds_f32_to_ordered_u32(f.z);
            unsigned int k3 = ds_f32_to_ordered_u32(f.w);
            ds_warp_hist_add(hist, (k0 >> shift) & 0xffu, lane, (k0 & prefix_mask) == cur_prefix);
            ds_warp_hist_add(hist, (k1 >> shift) & 0xffu, lane, (k1 & prefix_mask) == cur_prefix);
            ds_warp_hist_add(hist, (k2 >> shift) & 0xffu, lane, (k2 & prefix_mask) == cur_prefix);
            ds_warp_hist_add(hist, (k3 >> shift) & 0xffu, lane, (k3 & prefix_mask) == cur_prefix);
        }
        for (unsigned int lb = (bs_vec << 2) + tid; lb < local_num_blocks; lb += 512u) {
            unsigned int key = ds_f32_to_ordered_u32(bs_b[lb]);
            ds_warp_hist_add(hist, (key >> shift) & 0xffu, lane, (key & prefix_mask) == cur_prefix);
        }
        __syncthreads();
        if (tid == 0u) {
            unsigned int rem = sh_rem_k;
            unsigned int chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                unsigned int c = hist[bin];
                if (rem <= c) {
                    chosen = (unsigned int)bin;
                    break;
                }
                rem -= c;
            }
            sh_prefix = cur_prefix | (chosen << shift);
            sh_rem_k = rem;
        }
        prefix_mask |= (0xffu << shift);
        __syncthreads();
    }
    unsigned int threshold = sh_prefix;
    unsigned int eq_budget = sh_rem_k;
    unsigned int eq_so_far = 0u;
    unsigned int out_so_far = 0u;
    for (unsigned int base = 0u; base < local_num_blocks; base += 512u) {
        unsigned int lb = base + tid;
        float v = (lb < local_num_blocks) ? bs_b[lb] : neg_inf;
        unsigned int key = (lb < local_num_blocks) ? ds_f32_to_ordered_u32(v) : 0u;
        unsigned int is_gt = (lb < local_num_blocks && key > threshold) ? 1u : 0u;
        unsigned int is_eq = (lb < local_num_blocks && key == threshold) ? 1u : 0u;
        if (!__syncthreads_or(is_gt | is_eq)) continue;
        unsigned int eq_rank = eq_so_far;
        if (__syncthreads_or(is_eq)) {
            eq_rank = eq_so_far + ds_block512_excl_scan_u32(is_eq, tid, warp_totals, &sh_total);
            eq_so_far += sh_total;
        }
        unsigned int take = (is_gt || (is_eq && eq_rank < eq_budget)) ? 1u : 0u;
        if (__syncthreads_or(take)) {
            unsigned int out_pos = out_so_far + ds_block512_excl_scan_u32(take, tid, warp_totals, &sh_total);
            out_so_far += sh_total;
            if (take && out_pos < k) {
                out_b[out_pos * 2u] = __float_as_uint(v);
                out_b[out_pos * 2u + 1u] = blk_start + lb;
            }
        }
        __syncthreads();
    }
}

// Local sharded radix top-k emitting `[sub, topk, 2]` `(score_bits, global_slot)` pairs over this
// rank's shard `[k_start, min(comp_b, k_end))` with exact lower-index tie-breaking.
// Grid: `(sub, 1, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ void ds_select_topk_pairs_shard_batch(
    const float* __restrict__ scores,
    unsigned int* __restrict__ out_pairs,
    unsigned int score_stride,
    unsigned int pos0,
    unsigned int ratio,
    unsigned int topk,
    unsigned int k_start,
    unsigned int k_end
) {
    __shared__ unsigned int hist[2048];
    __shared__ unsigned int eq_keys[2048];
    __shared__ unsigned int eq_idxs[2048];
    __shared__ unsigned int gt_idxs[1024];
    __shared__ unsigned int warp_totals[16];
    __shared__ unsigned int sh_bin;
    __shared__ unsigned int sh_gt_count;
    __shared__ unsigned int sh_eq_count;
    __shared__ unsigned int sh_need;
    __shared__ unsigned int sh_prefix;
    __shared__ unsigned int sh_rem_k;
    __shared__ unsigned int sh_total;

    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;

    unsigned int comp_b = (pos0 + b + 1u) / ratio;
    unsigned int eff_end = (comp_b < k_end) ? comp_b : k_end;
    unsigned int local_len = (eff_end > k_start) ? (eff_end - k_start) : 0u;
    const float* sc_b = scores + (size_t)b * score_stride;
    unsigned int* out_b = out_pairs + (size_t)b * topk * 2u;
    unsigned int neg_inf_bits = 0xff800000u;

    unsigned int k = (topk < local_len) ? topk : local_len;
    for (unsigned int i = k + tid; i < topk; i += 512u) {
        out_b[i * 2u] = neg_inf_bits;
        out_b[i * 2u + 1u] = 0xffffffffu;
    }
    if (local_len == 0u || topk == 0u) return;

    if (k >= local_len) {
        for (unsigned int i = tid; i < local_len; i += 512u) {
            out_b[i * 2u] = __float_as_uint(__ldg(&sc_b[i]));
            out_b[i * 2u + 1u] = k_start + i;
        }
        return;
    }

    for (unsigned int i = tid; i < 2048u; i += 512u) hist[i] = 0u;
    __syncthreads();

    bool sc_aligned = (((uintptr_t)sc_b) & 15u) == 0u;
    unsigned int sc_vec = sc_aligned ? (local_len >> 2) : 0u;
    const float4* sc4 = reinterpret_cast<const float4*>(sc_b);
    for (unsigned int v = tid; v < sc_vec; v += 512u) {
        float4 f = __ldg(&sc4[v]);
        unsigned int active = __activemask();
        unsigned int b0 = ds_f32_to_ordered_u32(f.x) >> 21;
        unsigned int m0 = __match_any_sync(active, b0);
        if (lane == (unsigned int)(__ffs(m0) - 1)) atomicAdd(&hist[b0], __popc(m0));
        unsigned int b1 = ds_f32_to_ordered_u32(f.y) >> 21;
        unsigned int m1 = __match_any_sync(active, b1);
        if (lane == (unsigned int)(__ffs(m1) - 1)) atomicAdd(&hist[b1], __popc(m1));
        unsigned int b2 = ds_f32_to_ordered_u32(f.z) >> 21;
        unsigned int m2 = __match_any_sync(active, b2);
        if (lane == (unsigned int)(__ffs(m2) - 1)) atomicAdd(&hist[b2], __popc(m2));
        unsigned int b3 = ds_f32_to_ordered_u32(f.w) >> 21;
        unsigned int m3 = __match_any_sync(active, b3);
        if (lane == (unsigned int)(__ffs(m3) - 1)) atomicAdd(&hist[b3], __popc(m3));
    }
    for (unsigned int i = (sc_vec << 2) + tid; i < local_len; i += 512u) {
        unsigned int active = __activemask();
        unsigned int bi = ds_f32_to_ordered_u32(__ldg(&sc_b[i])) >> 21;
        unsigned int mi = __match_any_sync(active, bi);
        if (lane == (unsigned int)(__ffs(mi) - 1)) atomicAdd(&hist[bi], __popc(mi));
    }
    __syncthreads();

    unsigned int wsum = 0u;
    unsigned int wbase = warp * 128u;
    for (unsigned int off = lane; off < 128u; off += 32u) wsum += hist[wbase + off];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
    if (lane == 0u) warp_totals[warp] = wsum;
    __syncthreads();
    if (tid == 0u) {
        unsigned int rem = k;
        unsigned int gt = 0u;
        int chunk = 0;
        for (int w = 15; w >= 0; --w) {
            unsigned int c = warp_totals[w];
            if (rem <= c) { chunk = w; break; }
            rem -= c;
            gt += c;
        }
        unsigned int chosen = 0u;
        for (int bi = chunk * 128 + 127; bi >= chunk * 128; --bi) {
            unsigned int c = hist[bi];
            if (rem <= c) { chosen = (unsigned int)bi; break; }
            rem -= c;
            gt += c;
        }
        sh_bin = chosen;
        sh_gt_count = gt;
        sh_eq_count = hist[chosen];
        sh_need = rem;
        sh_prefix = chosen << 21;
        sh_rem_k = rem;
    }
    __syncthreads();

    unsigned int thresh_bin = sh_bin;
    unsigned int gt_count = sh_gt_count;
    unsigned int eq_count = sh_eq_count;
    unsigned int need = sh_need;

    if (eq_count <= 2048u && k <= 1024u) {
        unsigned int gt_so_far = 0u;
        unsigned int eq_so_far = 0u;
        unsigned int vec_elems = sc_vec << 2;
        for (unsigned int base = 0u; base < vec_elems; base += 2048u) {
            unsigned int v = (base >> 2) + tid;
            bool valid = (v < sc_vec);
            float4 f = valid ? __ldg(&sc4[v]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            unsigned int k0 = valid ? ds_f32_to_ordered_u32(f.x) : 0u;
            unsigned int k1 = valid ? ds_f32_to_ordered_u32(f.y) : 0u;
            unsigned int k2 = valid ? ds_f32_to_ordered_u32(f.z) : 0u;
            unsigned int k3 = valid ? ds_f32_to_ordered_u32(f.w) : 0u;
            unsigned int b0 = k0 >> 21;
            unsigned int b1 = k1 >> 21;
            unsigned int b2 = k2 >> 21;
            unsigned int b3 = k3 >> 21;
            unsigned int g0 = (valid && b0 > thresh_bin) ? 1u : 0u;
            unsigned int g1 = (valid && b1 > thresh_bin) ? 1u : 0u;
            unsigned int g2 = (valid && b2 > thresh_bin) ? 1u : 0u;
            unsigned int g3 = (valid && b3 > thresh_bin) ? 1u : 0u;
            unsigned int e0 = (valid && b0 == thresh_bin) ? 1u : 0u;
            unsigned int e1 = (valid && b1 == thresh_bin) ? 1u : 0u;
            unsigned int e2 = (valid && b2 == thresh_bin) ? 1u : 0u;
            unsigned int e3 = (valid && b3 == thresh_bin) ? 1u : 0u;
            unsigned int my_gt = g0 + g1 + g2 + g3;
            unsigned int my_eq = e0 + e1 + e2 + e3;
            if (!__syncthreads_or(my_gt | my_eq)) continue;
            unsigned int i0 = v << 2;
            if (__syncthreads_or(my_gt)) {
                unsigned int dst = gt_so_far + ds_block512_excl_scan_sum_u32(my_gt, tid, warp_totals, &sh_total);
                gt_so_far += sh_total;
                if (g0) gt_idxs[dst++] = i0;
                if (g1) gt_idxs[dst++] = i0 + 1u;
                if (g2) gt_idxs[dst++] = i0 + 2u;
                if (g3) gt_idxs[dst++] = i0 + 3u;
            }
            if (__syncthreads_or(my_eq)) {
                unsigned int dst = eq_so_far + ds_block512_excl_scan_sum_u32(my_eq, tid, warp_totals, &sh_total);
                eq_so_far += sh_total;
                if (e0) { eq_keys[dst] = k0; eq_idxs[dst] = i0; dst++; }
                if (e1) { eq_keys[dst] = k1; eq_idxs[dst] = i0 + 1u; dst++; }
                if (e2) { eq_keys[dst] = k2; eq_idxs[dst] = i0 + 2u; dst++; }
                if (e3) { eq_keys[dst] = k3; eq_idxs[dst] = i0 + 3u; dst++; }
            }
            __syncthreads();
        }
        for (unsigned int base = vec_elems; base < local_len; base += 512u) {
            unsigned int i = base + tid;
            bool valid = (i < local_len);
            unsigned int key = valid ? ds_f32_to_ordered_u32(__ldg(&sc_b[i])) : 0u;
            unsigned int bi = key >> 21;
            unsigned int is_gt = (valid && bi > thresh_bin) ? 1u : 0u;
            unsigned int is_eq = (valid && bi == thresh_bin) ? 1u : 0u;
            if (!__syncthreads_or(is_gt | is_eq)) continue;
            if (__syncthreads_or(is_gt)) {
                unsigned int dst = gt_so_far + ds_block512_excl_scan_u32(is_gt, tid, warp_totals, &sh_total);
                gt_so_far += sh_total;
                if (is_gt) gt_idxs[dst] = i;
            }
            if (__syncthreads_or(is_eq)) {
                unsigned int dst = eq_so_far + ds_block512_excl_scan_u32(is_eq, tid, warp_totals, &sh_total);
                eq_so_far += sh_total;
                if (is_eq) { eq_keys[dst] = key; eq_idxs[dst] = i; }
            }
            __syncthreads();
        }

        if (need == eq_count) {
            for (unsigned int p = tid; p < need; p += 512u) hist[p] = eq_idxs[p];
            __syncthreads();
        } else {
            for (unsigned int i = tid; i < 2048u; i += 512u) hist[i] = 0u;
            __syncthreads();
            for (unsigned int p = tid; p < eq_count; p += 512u) {
                ds_warp_hist_add(hist, (eq_keys[p] >> 10) & 0x7ffu, lane, true);
            }
            __syncthreads();
            unsigned int s_mid = 0u;
            for (unsigned int off = lane; off < 128u; off += 32u) s_mid += hist[wbase + off];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s_mid += __shfl_xor_sync(0xffffffffu, s_mid, off);
            if (lane == 0u) warp_totals[warp] = s_mid;
            __syncthreads();
            if (tid == 0u) {
                unsigned int rem = need;
                int chunk = 0;
                for (int w = 15; w >= 0; --w) {
                    unsigned int c = warp_totals[w];
                    if (rem <= c) { chunk = w; break; }
                    rem -= c;
                }
                unsigned int chosen = 0u;
                for (int bi = chunk * 128 + 127; bi >= chunk * 128; --bi) {
                    unsigned int c = hist[bi];
                    if (rem <= c) { chosen = (unsigned int)bi; break; }
                    rem -= c;
                }
                sh_prefix = (thresh_bin << 21) | (chosen << 10);
                sh_rem_k = rem;
            }
            __syncthreads();

            unsigned int prefix_22 = sh_prefix;
            for (unsigned int i = tid; i < 1024u; i += 512u) hist[i] = 0u;
            __syncthreads();
            for (unsigned int p = tid; p < eq_count; p += 512u) {
                unsigned int key = eq_keys[p];
                ds_warp_hist_add(hist, key & 0x3ffu, lane, (key & 0xfffffc00u) == prefix_22);
            }
            __syncthreads();
            unsigned int s_lo = 0u;
            unsigned int lbase = warp * 64u;
            for (unsigned int off = lane; off < 64u; off += 32u) s_lo += hist[lbase + off];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s_lo += __shfl_xor_sync(0xffffffffu, s_lo, off);
            if (lane == 0u) warp_totals[warp] = s_lo;
            __syncthreads();
            if (tid == 0u) {
                unsigned int rem = sh_rem_k;
                int chunk = 0;
                for (int w = 15; w >= 0; --w) {
                    unsigned int c = warp_totals[w];
                    if (rem <= c) { chunk = w; break; }
                    rem -= c;
                }
                unsigned int chosen = 0u;
                for (int bi = chunk * 64 + 63; bi >= chunk * 64; --bi) {
                    unsigned int c = hist[bi];
                    if (rem <= c) { chosen = (unsigned int)bi; break; }
                    rem -= c;
                }
                sh_prefix = prefix_22 | chosen;
                sh_rem_k = rem;
            }
            __syncthreads();

            unsigned int threshold = sh_prefix;
            unsigned int eq_budget = sh_rem_k;
            unsigned int tie_so_far = 0u;
            unsigned int kept_so_far = 0u;
            for (unsigned int base = 0u; base < eq_count; base += 512u) {
                unsigned int p = base + tid;
                unsigned int key = (p < eq_count) ? eq_keys[p] : 0u;
                unsigned int is_gt = (p < eq_count && key > threshold) ? 1u : 0u;
                unsigned int is_eq = (p < eq_count && key == threshold) ? 1u : 0u;
                unsigned int tie_rank = tie_so_far;
                if (__syncthreads_or(is_eq)) {
                    tie_rank = tie_so_far + ds_block512_excl_scan_u32(is_eq, tid, warp_totals, &sh_total);
                    tie_so_far += sh_total;
                }
                unsigned int take = (is_gt || (is_eq && tie_rank < eq_budget)) ? 1u : 0u;
                if (__syncthreads_or(take)) {
                    unsigned int dst = kept_so_far + ds_block512_excl_scan_u32(take, tid, warp_totals, &sh_total);
                    kept_so_far += sh_total;
                    if (take) hist[dst] = eq_idxs[p];
                }
                __syncthreads();
            }
        }

        for (unsigned int p = tid; p < gt_count; p += 512u) {
            unsigned int idx = gt_idxs[p];
            unsigned int lo = 0u, hi = need;
            while (lo < hi) {
                unsigned int mid = (lo + hi) >> 1;
                if (hist[mid] < idx) lo = mid + 1u; else hi = mid;
            }
            unsigned int out_pos = p + lo;
            out_b[out_pos * 2u] = __float_as_uint(__ldg(&sc_b[idx]));
            out_b[out_pos * 2u + 1u] = k_start + idx;
        }
        for (unsigned int p = tid; p < need; p += 512u) {
            unsigned int idx = hist[p];
            unsigned int lo = 0u, hi = gt_count;
            while (lo < hi) {
                unsigned int mid = (lo + hi) >> 1;
                if (gt_idxs[mid] < idx) lo = mid + 1u; else hi = mid;
            }
            unsigned int out_pos = p + lo;
            out_b[out_pos * 2u] = __float_as_uint(__ldg(&sc_b[idx]));
            out_b[out_pos * 2u + 1u] = k_start + idx;
        }
        return;
    }

    // Fallback path (`eq_count > 2048` or `k > 1024`): finish the remaining 21 bits in 2 passes.
    {
        unsigned int prefix_mask = 0xffe00000u;
        const int shifts[2] = { 10, 0 };
        const unsigned int bin_counts[2] = { 2048u, 1024u };
        const unsigned int masks[2] = { 0x7ffu, 0x3ffu };
        for (int pass = 0; pass < 2; ++pass) {
            int shift = shifts[pass];
            unsigned int nbins = bin_counts[pass];
            unsigned int bmask = masks[pass];
            for (unsigned int i = tid; i < nbins; i += 512u) hist[i] = 0u;
            __syncthreads();
            unsigned int cur_prefix = sh_prefix;
            for (unsigned int v = tid; v < sc_vec; v += 512u) {
                float4 f = __ldg(&sc4[v]);
                unsigned int k0 = ds_f32_to_ordered_u32(f.x);
                unsigned int k1 = ds_f32_to_ordered_u32(f.y);
                unsigned int k2 = ds_f32_to_ordered_u32(f.z);
                unsigned int k3 = ds_f32_to_ordered_u32(f.w);
                ds_warp_hist_add(hist, (k0 >> shift) & bmask, lane, (k0 & prefix_mask) == cur_prefix);
                ds_warp_hist_add(hist, (k1 >> shift) & bmask, lane, (k1 & prefix_mask) == cur_prefix);
                ds_warp_hist_add(hist, (k2 >> shift) & bmask, lane, (k2 & prefix_mask) == cur_prefix);
                ds_warp_hist_add(hist, (k3 >> shift) & bmask, lane, (k3 & prefix_mask) == cur_prefix);
            }
            for (unsigned int i = (sc_vec << 2) + tid; i < local_len; i += 512u) {
                unsigned int key = ds_f32_to_ordered_u32(__ldg(&sc_b[i]));
                ds_warp_hist_add(hist, (key >> shift) & bmask, lane, (key & prefix_mask) == cur_prefix);
            }
            __syncthreads();
            unsigned int per_w = nbins >> 4;
            unsigned int ws = 0u;
            unsigned int wb = warp * per_w;
            for (unsigned int off = lane; off < per_w; off += 32u) ws += hist[wb + off];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, off);
            if (lane == 0u) warp_totals[warp] = ws;
            __syncthreads();
            if (tid == 0u) {
                unsigned int rem = sh_rem_k;
                int chunk = 0;
                for (int w = 15; w >= 0; --w) {
                    unsigned int c = warp_totals[w];
                    if (rem <= c) { chunk = w; break; }
                    rem -= c;
                }
                unsigned int chosen = 0u;
                for (int bi = (int)((chunk + 1) * (int)per_w) - 1; bi >= chunk * (int)per_w; --bi) {
                    unsigned int c = hist[bi];
                    if (rem <= c) { chosen = (unsigned int)bi; break; }
                    rem -= c;
                }
                sh_prefix = cur_prefix | (chosen << shift);
                sh_rem_k = rem;
            }
            prefix_mask |= (bmask << shift);
            __syncthreads();
        }
    }
    unsigned int threshold = sh_prefix;
    unsigned int eq_budget = sh_rem_k;

    unsigned int eq_so_far = 0u;
    unsigned int out_so_far = 0u;
    for (unsigned int base = 0u; base < local_len; base += 512u) {
        unsigned int i = base + tid;
        float v = (i < local_len) ? __ldg(&sc_b[i]) : 0.0f;
        unsigned int key = (i < local_len) ? ds_f32_to_ordered_u32(v) : 0u;
        unsigned int is_gt = (i < local_len && key > threshold) ? 1u : 0u;
        unsigned int is_eq = (i < local_len && key == threshold) ? 1u : 0u;
        if (!__syncthreads_or(is_gt | is_eq)) continue;

        unsigned int eq_rank = eq_so_far;
        if (__syncthreads_or(is_eq)) {
            eq_rank = eq_so_far + ds_block512_excl_scan_u32(is_eq, tid, warp_totals, &sh_total);
            eq_so_far += sh_total;
        }

        unsigned int take = (is_gt || (is_eq && eq_rank < eq_budget)) ? 1u : 0u;
        if (__syncthreads_or(take)) {
            unsigned int out_pos = out_so_far + ds_block512_excl_scan_u32(take, tid, warp_totals, &sh_total);
            out_so_far += sh_total;
            if (take && out_pos < k) {
                out_b[out_pos * 2u] = __float_as_uint(v);
                out_b[out_pos * 2u + 1u] = k_start + i;
            }
        }
        __syncthreads();
    }
}

// Scatters contiguous `[rows, src_cols]` int32 rows into `dst` with row stride `dst_stride`.
// Grid: `(rows, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_scatter_i32_rows(
    const int* __restrict__ src,
    int* __restrict__ dst,
    unsigned int src_cols,
    unsigned int dst_stride
) {
    unsigned int b = blockIdx.x;
    const int* s = src + (size_t)b * src_cols;
    int* d = dst + (size_t)b * dst_stride;
    for (unsigned int c = threadIdx.x; c < src_cols; c += 256u) {
        d[c] = s[c];
    }
}

// Register-resident 128-thread `float4` sparse attention reading `(win_kv, comp_kv)` directly
// with ZERO `kv_gather` copy and ZERO global memory traffic for `oh` inside the KV loop!
// Supports any `head_dim <= 512` divisible by 4 (`d4 = head_dim / 4 <= 128`).
// Grid: `(n_heads, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_sparse_attn_token(
    const float* q,
    const float* win_kv,
    const float* comp_kv,
    const float* attn_sink,
    const int* all_idxs,
    float* out,
    unsigned int n_heads,
    unsigned int head_dim,
    unsigned int win_size,
    unsigned int n_slots,
    float inv_sqrt_d
) {
    __shared__ float warp_dot[4];
    unsigned int h = blockIdx.x;
    if (h >= n_heads) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int d4 = head_dim >> 2;

    const float4* qh = reinterpret_cast<const float4*>(q + (size_t)h * head_dim);
    float4 q_reg = (tid < d4) ? __ldg(&qh[tid]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float m = -1e30f;
    float l = 0.0f;

    for (unsigned int s = 0; s < n_slots; ++s) {
        int slot = __ldg(&all_idxs[s]);
        if (slot < 0) continue;
        const float* kv_ptr = ((unsigned int)slot < win_size)
            ? (win_kv + (size_t)slot * head_dim)
            : (comp_kv + (size_t)((unsigned int)slot - win_size) * head_dim);
        float4 k_reg = (tid < d4)
            ? __ldg(&reinterpret_cast<const float4*>(kv_ptr)[tid])
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float dot = q_reg.x * k_reg.x + q_reg.y * k_reg.y + q_reg.z * k_reg.z + q_reg.w * k_reg.w;
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (lane == 0) warp_dot[warp] = dot;
        __syncthreads();
        float total_dot = warp_dot[0] + warp_dot[1] + warp_dot[2] + warp_dot[3];

        float score = total_dot * inv_sqrt_d;
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = fmaf(l, alpha, p);
        o_reg.x = fmaf(o_reg.x, alpha, p * k_reg.x);
        o_reg.y = fmaf(o_reg.y, alpha, p * k_reg.y);
        o_reg.z = fmaf(o_reg.z, alpha, p * k_reg.z);
        o_reg.w = fmaf(o_reg.w, alpha, p * k_reg.w);
        m = m_new;
    }

    float sink_term = expf(attn_sink[h] - m);
    float inv_denom = 1.0f / (l + sink_term);
    if (tid < d4) {
        float4* oh = reinterpret_cast<float4*>(out + (size_t)h * head_dim);
        oh[tid] = make_float4(o_reg.x * inv_denom, o_reg.y * inv_denom, o_reg.z * inv_denom, o_reg.w * inv_denom);
    }
}

// Split-K Multi-Head FlashMQA sparse attention:
// - 8 warps/CTA, 2 heads/warp = 16 heads/CTA sharing one cooperative 8-slot `float4` KV tile in smem
// - Zero reloads of KV between Q*K^T and P*V, 8x fewer barriers, warp-shuffle dot products
// - Grid `(ceil(n_heads / 16), num_splits, 1)` schedules all head groups for the same KV split together
//   so they share the KV slice in L2 cache (~64x less DRAM traffic than 1-CTA-per-head).
// - When `num_splits == 1`, normalizes with `attn_sink` and writes `out` directly (zero combine launch).
// Supports any `head_dim <= 512` divisible by 4 (`d4 <= 128`) and `num_splits <= 64`.
template <bool FP4_COMP_KV>
__device__ __forceinline__ void ds_sparse_attn_splitk_impl(
    const float* q,
    const float* win_kv,
    const void* comp_kv_raw,
    const float* attn_sink,
    const int* all_idxs,
    float* out,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    unsigned int n_heads,
    unsigned int head_dim,
    unsigned int win_size,
    unsigned int n_slots,
    unsigned int num_splits,
    float inv_sqrt_d
) {
    __shared__ float4 smem_kv[8 * 128];
    __shared__ int smem_valid[8];

    unsigned int lane = threadIdx.x;
    unsigned int warp = threadIdx.y;
    unsigned int d4 = head_dim >> 2;
    unsigned int h0 = blockIdx.x * 16u + warp * 2u;
    unsigned int h1 = h0 + 1u;
    bool has0 = h0 < n_heads;
    bool has1 = h1 < n_heads;

    float4 q0[4];
    float4 q1[4];
    float4 o0[4];
    float4 o1[4];
    const float4* q0_ptr = has0 ? reinterpret_cast<const float4*>(q + (size_t)h0 * head_dim) : nullptr;
    const float4* q1_ptr = has1 ? reinterpret_cast<const float4*>(q + (size_t)h1 * head_dim) : nullptr;
    #pragma unroll
    for (unsigned int k = 0; k < 4u; ++k) {
        unsigned int i = lane + k * 32u;
        q0[k] = (has0 && i < d4) ? __ldg(&q0_ptr[i]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        q1[k] = (has1 && i < d4) ? __ldg(&q1_ptr[i]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o0[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o1[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m0 = -3.402823466e+38f;
    float l0 = 0.0f;
    float m1 = -3.402823466e+38f;
    float l1 = 0.0f;

    unsigned int split = blockIdx.y;
    unsigned int per_split = (n_slots + num_splits - 1u) / num_splits;
    unsigned int s_start = split * per_split;
    unsigned int s_end = s_start + per_split;
    if (s_end > n_slots) s_end = n_slots;

    for (unsigned int tile_base = s_start; tile_base < s_end; tile_base += 8u) {
        if (tile_base > s_start) __syncthreads();
        unsigned int s_idx = tile_base + warp;
        int valid = 0;
        if (s_idx < s_end) {
            int slot = __ldg(&all_idxs[s_idx]);
            if (slot >= 0) {
                valid = 1;
                float4* dst = smem_kv + (size_t)warp * d4;
                if ((unsigned int)slot < win_size) {
                    const float4* src = reinterpret_cast<const float4*>(win_kv + (size_t)slot * head_dim);
                    #pragma unroll
                    for (unsigned int k = 0; k < 4u; ++k) {
                        unsigned int i = lane + k * 32u;
                        if (i < d4) dst[i] = __ldg(&src[i]);
                    }
                } else if constexpr (FP4_COMP_KV) {
                    const unsigned char* row_ptr = reinterpret_cast<const unsigned char*>(comp_kv_raw)
                        + (size_t)((unsigned int)slot - win_size) * 288u;
                    uint2 c = __ldg(reinterpret_cast<const uint2*>(row_ptr) + lane);
                    float sc = ds_decode_e4m3x2(__ldg(row_ptr + 256u + lane), 0u).x;
                    float2 p0, p1, p2, p3, p4, p5, p6, p7;
                    ds_decode_e2m1x8(c.x, p0, p1, p2, p3);
                    ds_decode_e2m1x8(c.y, p4, p5, p6, p7);
                    dst[lane * 4u]      = make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc);
                    dst[lane * 4u + 1u] = make_float4(p2.x * sc, p2.y * sc, p3.x * sc, p3.y * sc);
                    dst[lane * 4u + 2u] = make_float4(p4.x * sc, p4.y * sc, p5.x * sc, p5.y * sc);
                    dst[lane * 4u + 3u] = make_float4(p6.x * sc, p6.y * sc, p7.x * sc, p7.y * sc);
                } else {
                    const unsigned short* comp_kv = reinterpret_cast<const unsigned short*>(comp_kv_raw);
                    const uint2* src = reinterpret_cast<const uint2*>(
                        comp_kv + (size_t)((unsigned int)slot - win_size) * head_dim);
                    #pragma unroll
                    for (unsigned int k = 0; k < 4u; ++k) {
                        unsigned int i = lane + k * 32u;
                        if (i < d4) {
                            uint2 raw = __ldg(&src[i]);
                            dst[i] = make_float4(
                                __uint_as_float(raw.x << 16),
                                __uint_as_float(raw.x & 0xffff0000u),
                                __uint_as_float(raw.y << 16),
                                __uint_as_float(raw.y & 0xffff0000u)
                            );
                        }
                    }
                }
            }
        }
        if (lane == 0) smem_valid[warp] = valid;
        __syncthreads();

        if (has0 || has1) {
            #pragma unroll
            for (unsigned int j = 0; j < 8u; ++j) {
                if (!smem_valid[j]) continue;
                const float4* kv_sm = smem_kv + (size_t)j * d4;
                float4 kv_r[4];
                float dot0 = 0.0f;
                float dot1 = 0.0f;
                #pragma unroll
                for (unsigned int k = 0; k < 4u; ++k) {
                    unsigned int i = lane + k * 32u;
                    float4 v = (i < d4) ? kv_sm[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    kv_r[k] = v;
                    dot0 = fmaf(q0[k].x, v.x, dot0);
                    dot0 = fmaf(q0[k].y, v.y, dot0);
                    dot0 = fmaf(q0[k].z, v.z, dot0);
                    dot0 = fmaf(q0[k].w, v.w, dot0);
                    dot1 = fmaf(q1[k].x, v.x, dot1);
                    dot1 = fmaf(q1[k].y, v.y, dot1);
                    dot1 = fmaf(q1[k].z, v.z, dot1);
                    dot1 = fmaf(q1[k].w, v.w, dot1);
                }
                for (int off = 16; off > 0; off >>= 1) {
                    dot0 += __shfl_xor_sync(0xffffffffu, dot0, off);
                    dot1 += __shfl_xor_sync(0xffffffffu, dot1, off);
                }

                if (has0) {
                    float sc0 = dot0 * inv_sqrt_d;
                    float m0_new = (l0 == 0.0f) ? sc0 : fmaxf(m0, sc0);
                    float a0 = (l0 == 0.0f) ? 0.0f : expf(m0 - m0_new);
                    float p0 = expf(sc0 - m0_new);
                    l0 = fmaf(l0, a0, p0);
                    m0 = m0_new;
                    #pragma unroll
                    for (unsigned int k = 0; k < 4u; ++k) {
                        o0[k].x = fmaf(o0[k].x, a0, p0 * kv_r[k].x);
                        o0[k].y = fmaf(o0[k].y, a0, p0 * kv_r[k].y);
                        o0[k].z = fmaf(o0[k].z, a0, p0 * kv_r[k].z);
                        o0[k].w = fmaf(o0[k].w, a0, p0 * kv_r[k].w);
                    }
                }
                if (has1) {
                    float sc1 = dot1 * inv_sqrt_d;
                    float m1_new = (l1 == 0.0f) ? sc1 : fmaxf(m1, sc1);
                    float a1 = (l1 == 0.0f) ? 0.0f : expf(m1 - m1_new);
                    float p1 = expf(sc1 - m1_new);
                    l1 = fmaf(l1, a1, p1);
                    m1 = m1_new;
                    #pragma unroll
                    for (unsigned int k = 0; k < 4u; ++k) {
                        o1[k].x = fmaf(o1[k].x, a1, p1 * kv_r[k].x);
                        o1[k].y = fmaf(o1[k].y, a1, p1 * kv_r[k].y);
                        o1[k].z = fmaf(o1[k].z, a1, p1 * kv_r[k].z);
                        o1[k].w = fmaf(o1[k].w, a1, p1 * kv_r[k].w);
                    }
                }
            }
        }
    }

    if (num_splits == 1u) {
        if (has0) {
            float sk = attn_sink[h0];
            float mf = (l0 == 0.0f) ? sk : fmaxf(m0, sk);
            float ao = (l0 == 0.0f) ? 0.0f : expf(m0 - mf);
            float scale = ao / (l0 * ao + expf(sk - mf));
            float4* oh = reinterpret_cast<float4*>(out + (size_t)h0 * head_dim);
            #pragma unroll
            for (unsigned int k = 0; k < 4u; ++k) {
                unsigned int i = lane + k * 32u;
                if (i < d4) {
                    oh[i] = make_float4(o0[k].x * scale, o0[k].y * scale, o0[k].z * scale, o0[k].w * scale);
                }
            }
        }
        if (has1) {
            float sk = attn_sink[h1];
            float mf = (l1 == 0.0f) ? sk : fmaxf(m1, sk);
            float ao = (l1 == 0.0f) ? 0.0f : expf(m1 - mf);
            float scale = ao / (l1 * ao + expf(sk - mf));
            float4* oh = reinterpret_cast<float4*>(out + (size_t)h1 * head_dim);
            #pragma unroll
            for (unsigned int k = 0; k < 4u; ++k) {
                unsigned int i = lane + k * 32u;
                if (i < d4) {
                    oh[i] = make_float4(o1[k].x * scale, o1[k].y * scale, o1[k].z * scale, o1[k].w * scale);
                }
            }
        }
    } else {
        if (has0) {
            size_t slot_h = (size_t)split * n_heads + h0;
            float4* po = reinterpret_cast<float4*>(partial_o + slot_h * head_dim);
            #pragma unroll
            for (unsigned int k = 0; k < 4u; ++k) {
                unsigned int i = lane + k * 32u;
                if (i < d4) po[i] = o0[k];
            }
            if (lane == 0) {
                partial_m[slot_h] = m0;
                partial_l[slot_h] = l0;
            }
        }
        if (has1) {
            size_t slot_h = (size_t)split * n_heads + h1;
            float4* po = reinterpret_cast<float4*>(partial_o + slot_h * head_dim);
            #pragma unroll
            for (unsigned int k = 0; k < 4u; ++k) {
                unsigned int i = lane + k * 32u;
                if (i < d4) po[i] = o1[k];
            }
            if (lane == 0) {
                partial_m[slot_h] = m1;
                partial_l[slot_h] = l1;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ds_sparse_attn_splitk(
    const float* q,
    const float* win_kv,
    const unsigned short* comp_kv,
    const float* attn_sink,
    const int* all_idxs,
    float* out,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    unsigned int n_heads,
    unsigned int head_dim,
    unsigned int win_size,
    unsigned int n_slots,
    unsigned int num_splits,
    float inv_sqrt_d
) {
    ds_sparse_attn_splitk_impl<false>(
        q, win_kv, comp_kv, attn_sink, all_idxs, out, partial_o, partial_m, partial_l,
        n_heads, head_dim, win_size, n_slots, num_splits, inv_sqrt_d
    );
}

extern "C" __global__ __launch_bounds__(256, 2) void ds_sparse_attn_splitk_fp4(
    const float* q,
    const float* win_kv,
    const unsigned char* comp_kv,
    const float* attn_sink,
    const int* all_idxs,
    float* out,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    unsigned int n_heads,
    unsigned int head_dim,
    unsigned int win_size,
    unsigned int n_slots,
    unsigned int num_splits,
    float inv_sqrt_d
) {
    ds_sparse_attn_splitk_impl<true>(
        q, win_kv, comp_kv, attn_sink, all_idxs, out, partial_o, partial_m, partial_l,
        n_heads, head_dim, win_size, n_slots, num_splits, inv_sqrt_d
    );
}

// Combines Split-K partial outputs `(partial_o, partial_m, partial_l)` with `attn_sink`.
// Grid: `(n_heads, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_sparse_attn_combine(
    const float* partial_o,
    const float* partial_m,
    const float* partial_l,
    const float* attn_sink,
    float* out,
    unsigned int n_heads,
    unsigned int head_dim,
    unsigned int num_splits
) {
    __shared__ float split_w[64];
    unsigned int h = blockIdx.x;
    if (h >= n_heads) return;
    unsigned int tid = threadIdx.x;
    unsigned int d4 = head_dim >> 2;

    if (tid == 0) {
        float sk = attn_sink[h];
        float m_tot = sk;
        for (unsigned int s = 0; s < num_splits; ++s) {
            size_t idx = (size_t)s * n_heads + h;
            if (partial_l[idx] > 0.0f) {
                m_tot = fmaxf(m_tot, partial_m[idx]);
            }
        }
        float l_tot = expf(sk - m_tot);
        for (unsigned int s = 0; s < num_splits; ++s) {
            size_t idx = (size_t)s * n_heads + h;
            float ls = partial_l[idx];
            if (ls > 0.0f) {
                float ws = expf(partial_m[idx] - m_tot);
                split_w[s] = ws;
                l_tot = fmaf(ls, ws, l_tot);
            } else {
                split_w[s] = 0.0f;
            }
        }
        float inv_l = 1.0f / l_tot;
        for (unsigned int s = 0; s < num_splits; ++s) {
            split_w[s] *= inv_l;
        }
    }
    __syncthreads();

    if (tid < d4) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (unsigned int s = 0; s < num_splits; ++s) {
            float w = split_w[s];
            if (w == 0.0f) continue;
            const float4* po = reinterpret_cast<const float4*>(
                partial_o + ((size_t)s * n_heads + h) * head_dim
            );
            float4 v = __ldg(&po[tid]);
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        float4* oh = reinterpret_cast<float4*>(out + (size_t)h * head_dim);
        oh[tid] = acc;
    }
}

// Batched Split-K Multi-Head FlashMQA sparse attention across `batch` tokens in ONE launch.
// Slot index convention in `all_idxs[tok * all_idxs_stride + s]`:
//   - `< 0`: masked/padding (skip)
//   - `[0, win_size)`: pre-batch `win_kv`
//   - `[win_size, win_size + batch_kv_len)`: current-batch `batch_kv` (`scratch.wkv`)
//   - `>= win_size + batch_kv_len`: `comp_kv`
// Set `all_idxs_stride = 0` when all tokens share one index table (e.g. DSpark bidirectional draft).
// Grid: `(ceil(n_heads / 16), num_splits, batch)`, Block: `(32, 8, 1)`.
extern "C" __global__ __launch_bounds__(256, 2) void ds_sparse_attn_splitk_batch(
    const float* __restrict__ q,
    const float* __restrict__ win_kv,
    const float* __restrict__ batch_kv,
    const unsigned short* __restrict__ comp_kv,
    const float* __restrict__ attn_sink,
    const int* __restrict__ all_idxs,
    float* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    unsigned int n_heads,
    unsigned int head_dim,
    unsigned int win_size,
    unsigned int batch_kv_len,
    unsigned int all_idxs_stride,
    unsigned int n_slots,
    unsigned int num_splits,
    float inv_sqrt_d
) {
    __shared__ float4 smem_kv[8 * 128];
    __shared__ int smem_valid[8];

    unsigned int lane = threadIdx.x;
    unsigned int warp = threadIdx.y;
    unsigned int d4 = head_dim >> 2;
    unsigned int tok = blockIdx.z;
    unsigned int h0 = blockIdx.x * 16u + warp * 2u;
    unsigned int h1 = h0 + 1u;
    bool has0 = h0 < n_heads;
    bool has1 = h1 < n_heads;

    q += (size_t)tok * n_heads * head_dim;
    out += (size_t)tok * n_heads * head_dim;
    all_idxs += (size_t)tok * all_idxs_stride;
    unsigned int comp_base = win_size + batch_kv_len;

    float4 q0[4];
    float4 q1[4];
    float4 o0[4];
    float4 o1[4];
    const float4* q0_ptr = has0 ? reinterpret_cast<const float4*>(q + (size_t)h0 * head_dim) : nullptr;
    const float4* q1_ptr = has1 ? reinterpret_cast<const float4*>(q + (size_t)h1 * head_dim) : nullptr;
    #pragma unroll
    for (unsigned int k = 0; k < 4u; ++k) {
        unsigned int i = lane + k * 32u;
        q0[k] = (has0 && i < d4) ? __ldg(&q0_ptr[i]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        q1[k] = (has1 && i < d4) ? __ldg(&q1_ptr[i]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o0[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o1[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m0 = -3.402823466e+38f;
    float l0 = 0.0f;
    float m1 = -3.402823466e+38f;
    float l1 = 0.0f;

    unsigned int split = blockIdx.y;
    unsigned int per_split = (n_slots + num_splits - 1u) / num_splits;
    unsigned int s_start = split * per_split;
    unsigned int s_end = s_start + per_split;
    if (s_end > n_slots) s_end = n_slots;

    for (unsigned int tile_base = s_start; tile_base < s_end; tile_base += 8u) {
        if (tile_base > s_start) __syncthreads();
        unsigned int s_idx = tile_base + warp;
        int valid = 0;
        if (s_idx < s_end) {
            int slot = __ldg(&all_idxs[s_idx]);
            if (slot >= 0) {
                valid = 1;
                unsigned int us = (unsigned int)slot;
                float4* dst = smem_kv + (size_t)warp * d4;
                if (us < comp_base) {
                    const float* kv_ptr = (us < win_size)
                        ? (win_kv + (size_t)us * head_dim)
                        : (batch_kv + (size_t)(us - win_size) * head_dim);
                    const float4* src = reinterpret_cast<const float4*>(kv_ptr);
                    #pragma unroll
                    for (unsigned int k = 0; k < 4u; ++k) {
                        unsigned int i = lane + k * 32u;
                        if (i < d4) dst[i] = __ldg(&src[i]);
                    }
                } else {
                    const uint2* src = reinterpret_cast<const uint2*>(comp_kv + (size_t)(us - comp_base) * head_dim);
                    #pragma unroll
                    for (unsigned int k = 0; k < 4u; ++k) {
                        unsigned int i = lane + k * 32u;
                        if (i < d4) {
                            uint2 raw = __ldg(&src[i]);
                            dst[i] = make_float4(
                                __uint_as_float(raw.x << 16),
                                __uint_as_float(raw.x & 0xffff0000u),
                                __uint_as_float(raw.y << 16),
                                __uint_as_float(raw.y & 0xffff0000u)
                            );
                        }
                    }
                }
            }
        }
        if (lane == 0u) smem_valid[warp] = valid;
        __syncthreads();

        if (has0 || has1) {
            #pragma unroll
            for (unsigned int j = 0; j < 8u; ++j) {
                if (!smem_valid[j]) continue;
                const float4* kv_sm = smem_kv + (size_t)j * d4;
                float4 kv_r[4];
                float dot0 = 0.0f;
                float dot1 = 0.0f;
                #pragma unroll
                for (unsigned int k = 0; k < 4u; ++k) {
                    unsigned int i = lane + k * 32u;
                    float4 v = (i < d4) ? kv_sm[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    kv_r[k] = v;
                    dot0 = fmaf(q0[k].x, v.x, dot0);
                    dot0 = fmaf(q0[k].y, v.y, dot0);
                    dot0 = fmaf(q0[k].z, v.z, dot0);
                    dot0 = fmaf(q0[k].w, v.w, dot0);
                    dot1 = fmaf(q1[k].x, v.x, dot1);
                    dot1 = fmaf(q1[k].y, v.y, dot1);
                    dot1 = fmaf(q1[k].z, v.z, dot1);
                    dot1 = fmaf(q1[k].w, v.w, dot1);
                }
                for (int off = 16; off > 0; off >>= 1) {
                    dot0 += __shfl_xor_sync(0xffffffffu, dot0, off);
                    dot1 += __shfl_xor_sync(0xffffffffu, dot1, off);
                }

                if (has0) {
                    float sc0 = dot0 * inv_sqrt_d;
                    float m0_new = (l0 == 0.0f) ? sc0 : fmaxf(m0, sc0);
                    float a0 = (l0 == 0.0f) ? 0.0f : expf(m0 - m0_new);
                    float p0 = expf(sc0 - m0_new);
                    l0 = fmaf(l0, a0, p0);
                    m0 = m0_new;
                    #pragma unroll
                    for (unsigned int k = 0; k < 4u; ++k) {
                        o0[k].x = fmaf(o0[k].x, a0, p0 * kv_r[k].x);
                        o0[k].y = fmaf(o0[k].y, a0, p0 * kv_r[k].y);
                        o0[k].z = fmaf(o0[k].z, a0, p0 * kv_r[k].z);
                        o0[k].w = fmaf(o0[k].w, a0, p0 * kv_r[k].w);
                    }
                }
                if (has1) {
                    float sc1 = dot1 * inv_sqrt_d;
                    float m1_new = (l1 == 0.0f) ? sc1 : fmaxf(m1, sc1);
                    float a1 = (l1 == 0.0f) ? 0.0f : expf(m1 - m1_new);
                    float p1 = expf(sc1 - m1_new);
                    l1 = fmaf(l1, a1, p1);
                    m1 = m1_new;
                    #pragma unroll
                    for (unsigned int k = 0; k < 4u; ++k) {
                        o1[k].x = fmaf(o1[k].x, a1, p1 * kv_r[k].x);
                        o1[k].y = fmaf(o1[k].y, a1, p1 * kv_r[k].y);
                        o1[k].z = fmaf(o1[k].z, a1, p1 * kv_r[k].z);
                        o1[k].w = fmaf(o1[k].w, a1, p1 * kv_r[k].w);
                    }
                }
            }
        }
    }

    if (num_splits == 1u) {
        if (has0) {
            float sk = attn_sink[h0];
            float mf = (l0 == 0.0f) ? sk : fmaxf(m0, sk);
            float ao = (l0 == 0.0f) ? 0.0f : expf(m0 - mf);
            float scale = ao / (l0 * ao + expf(sk - mf));
            float4* oh = reinterpret_cast<float4*>(out + (size_t)h0 * head_dim);
            #pragma unroll
            for (unsigned int k = 0; k < 4u; ++k) {
                unsigned int i = lane + k * 32u;
                if (i < d4) {
                    oh[i] = make_float4(o0[k].x * scale, o0[k].y * scale, o0[k].z * scale, o0[k].w * scale);
                }
            }
        }
        if (has1) {
            float sk = attn_sink[h1];
            float mf = (l1 == 0.0f) ? sk : fmaxf(m1, sk);
            float ao = (l1 == 0.0f) ? 0.0f : expf(m1 - mf);
            float scale = ao / (l1 * ao + expf(sk - mf));
            float4* oh = reinterpret_cast<float4*>(out + (size_t)h1 * head_dim);
            #pragma unroll
            for (unsigned int k = 0; k < 4u; ++k) {
                unsigned int i = lane + k * 32u;
                if (i < d4) {
                    oh[i] = make_float4(o1[k].x * scale, o1[k].y * scale, o1[k].z * scale, o1[k].w * scale);
                }
            }
        }
    } else {
        size_t tok_split_base = ((size_t)tok * num_splits + split) * n_heads;
        if (has0) {
            size_t slot_h = tok_split_base + h0;
            float4* po = reinterpret_cast<float4*>(partial_o + slot_h * head_dim);
            #pragma unroll
            for (unsigned int k = 0; k < 4u; ++k) {
                unsigned int i = lane + k * 32u;
                if (i < d4) po[i] = o0[k];
            }
            if (lane == 0u) {
                partial_m[slot_h] = m0;
                partial_l[slot_h] = l0;
            }
        }
        if (has1) {
            size_t slot_h = tok_split_base + h1;
            float4* po = reinterpret_cast<float4*>(partial_o + slot_h * head_dim);
            #pragma unroll
            for (unsigned int k = 0; k < 4u; ++k) {
                unsigned int i = lane + k * 32u;
                if (i < d4) po[i] = o1[k];
            }
            if (lane == 0u) {
                partial_m[slot_h] = m1;
                partial_l[slot_h] = l1;
            }
        }
    }
}

// Batched Split-K combine for `ds_sparse_attn_splitk_batch`.
// Grid: `(n_heads, batch, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_sparse_attn_combine_batch(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ attn_sink,
    float* __restrict__ out,
    unsigned int n_heads,
    unsigned int head_dim,
    unsigned int num_splits
) {
    __shared__ float split_w[64];
    unsigned int h = blockIdx.x;
    unsigned int tok = blockIdx.y;
    if (h >= n_heads) return;
    unsigned int tid = threadIdx.x;
    unsigned int d4 = head_dim >> 2;
    size_t tok_base = (size_t)tok * num_splits * n_heads;

    if (tid == 0u) {
        float sk = attn_sink[h];
        float m_tot = sk;
        for (unsigned int s = 0u; s < num_splits; ++s) {
            size_t idx = tok_base + (size_t)s * n_heads + h;
            if (partial_l[idx] > 0.0f) {
                m_tot = fmaxf(m_tot, partial_m[idx]);
            }
        }
        float l_tot = expf(sk - m_tot);
        for (unsigned int s = 0u; s < num_splits; ++s) {
            size_t idx = tok_base + (size_t)s * n_heads + h;
            float ls = partial_l[idx];
            if (ls > 0.0f) {
                float ws = expf(partial_m[idx] - m_tot);
                split_w[s] = ws;
                l_tot = fmaf(ls, ws, l_tot);
            } else {
                split_w[s] = 0.0f;
            }
        }
        float inv_l = 1.0f / l_tot;
        for (unsigned int s = 0u; s < num_splits; ++s) {
            split_w[s] *= inv_l;
        }
    }
    __syncthreads();

    if (tid < d4) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (unsigned int s = 0u; s < num_splits; ++s) {
            float w = split_w[s];
            if (w == 0.0f) continue;
            const float4* po = reinterpret_cast<const float4*>(
                partial_o + (tok_base + (size_t)s * n_heads + h) * head_dim
            );
            float4 v = __ldg(&po[tid]);
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        float4* oh = reinterpret_cast<float4*>(out + ((size_t)tok * n_heads + h) * head_dim);
        oh[tid] = acc;
    }
}

// Block-diagonal `wo_a` stored directly in 2D [32, 32] FP8 + UE8M0 (4x less VRAM & traffic than f32!).
// Rounds each decoded weight `e4m3 * scale` to exact BF16 in registers to match `convert.py:157-173`.
// Grid: `((o_groups * o_lora_rank + 3) / 4, 1, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_grouped_wo_a_fp8(
    const float* attn_o_q,
    const unsigned char* wo_a_vals,
    const unsigned char* wo_a_scales,
    float* wo_mid,
    unsigned int o_groups,
    unsigned int group_in,
    unsigned int o_lora_rank
) {
    unsigned int row_global = blockIdx.x * 4u + threadIdx.y;
    unsigned int total_rows = o_groups * o_lora_rank;
    if (row_global >= total_rows) return;
    unsigned int g = row_global / o_lora_rank;
    unsigned int lane = threadIdx.x;
    unsigned int col_blocks = group_in >> 5;
    unsigned int row_block = row_global >> 5;
    const uint4* row_vals = reinterpret_cast<const uint4*>(wo_a_vals + (size_t)row_global * group_in);
    const unsigned char* row_scales = wo_a_scales + (size_t)row_block * col_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(attn_o_q + (size_t)g * group_in);

    float acc = 0.0f;
    for (unsigned int b = lane; b < col_blocks; b += 32u) {
        float ws = ds_e8m0_to_f32(__ldg(&row_scales[b]));
        uint4 v0 = __ldg(&row_vals[b << 1]);
        uint4 v1 = __ldg(&row_vals[(b << 1) + 1]);
        const float4* xb = x4 + (b << 3);
        float2 p0, p1;
        unsigned int words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        #pragma unroll
        for (unsigned int wi = 0; wi < 8u; ++wi) {
            ds_decode_e4m3x4(words[wi], p0, p1);
            float4 xv = __ldg(&xb[wi]);
            acc = fmaf(ds_bf16_round_f32(p0.x * ws), xv.x, acc);
            acc = fmaf(ds_bf16_round_f32(p0.y * ws), xv.y, acc);
            acc = fmaf(ds_bf16_round_f32(p1.x * ws), xv.z, acc);
            acc = fmaf(ds_bf16_round_f32(p1.y * ws), xv.w, acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) wo_mid[row_global] = acc;
}

// Block-diagonal `wo_a` stored in BF16 (for BF16 checkpoints, 2x smaller than f32).
// Grid: `((o_groups * o_lora_rank + 3) / 4, 1, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_grouped_wo_a_bf16(
    const float* attn_o_q,
    const unsigned short* wo_a_bf16,
    float* wo_mid,
    unsigned int o_groups,
    unsigned int group_in,
    unsigned int o_lora_rank
) {
    unsigned int row_global = blockIdx.x * 4u + threadIdx.y;
    unsigned int total_rows = o_groups * o_lora_rank;
    if (row_global >= total_rows) return;
    unsigned int g = row_global / o_lora_rank;
    unsigned int lane = threadIdx.x;
    unsigned int chunks = group_in >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(wo_a_bf16 + (size_t)row_global * group_in);
    const float4* x4 = reinterpret_cast<const float4*>(attn_o_q + (size_t)g * group_in);

    float acc = 0.0f;
    for (unsigned int c = lane; c < chunks; c += 32u) {
        uint4 wv = __ldg(&w4[c]);
        float4 xa = __ldg(&x4[c << 1]);
        float4 xb = __ldg(&x4[(c << 1) + 1]);
        acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc);
        acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc);
        acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc);
        acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc);
        acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) wo_mid[row_global] = acc;
}

// Signed-sqrt gated Engram injection into `streams[s * hidden .. (s + 1) * hidden]`.
// Grid: `(hc_mult, batch, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_engram_inject(
    float* streams,
    const float* kv_proj,
    const float* q_weight,
    const float* k_weight,
    unsigned int hc_mult,
    unsigned int hidden,
    float eps
) {
    __shared__ float warp_q[8];
    __shared__ float warp_k[8];
    __shared__ float warp_dot[8];
    unsigned int s = blockIdx.x;
    if (s >= hc_mult) return;
    unsigned int tok = blockIdx.y;
    streams += (size_t)tok * hc_mult * hidden;
    kv_proj += (size_t)tok * (hc_mult + 1u) * hidden;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;

    float* h_stream = streams + (size_t)s * hidden;
    const float* k_in = kv_proj + (size_t)s * hidden;
    const float* v_in = kv_proj + (size_t)hc_mult * hidden;
    const float* qw = q_weight + (size_t)s * hidden;
    const float* kw = k_weight + (size_t)s * hidden;

    // Fast path for `hidden <= 5120 && hidden % 4 == 0`: cache `h_stream` and `k_in` in
    // `float4` registers once so pass 2 and pass 3 avoid re-reading them from DRAM.
    if ((hidden & 3u) == 0u && hidden <= 5120u) {
        unsigned int n4 = hidden >> 2;
        float4* h4 = reinterpret_cast<float4*>(h_stream);
        const float4* k4 = reinterpret_cast<const float4*>(k_in);
        const float4* v4 = reinterpret_cast<const float4*>(v_in);
        const float4* qw4 = reinterpret_cast<const float4*>(qw);
        const float4* kw4 = reinterpret_cast<const float4*>(kw);

        float4 qv_reg[5];
        float4 kv_reg[5];
        float sq_q = 0.0f;
        float sq_k = 0.0f;
        unsigned int slot = 0u;
        for (unsigned int idx = tid; idx < n4; idx += 256u, ++slot) {
            float4 qv = h4[idx];
            float4 kv = __ldg(&k4[idx]);
            qv_reg[slot] = qv;
            kv_reg[slot] = kv;
            sq_q = fmaf(qv.x, qv.x, sq_q);
            sq_q = fmaf(qv.y, qv.y, sq_q);
            sq_q = fmaf(qv.z, qv.z, sq_q);
            sq_q = fmaf(qv.w, qv.w, sq_q);
            sq_k = fmaf(kv.x, kv.x, sq_k);
            sq_k = fmaf(kv.y, kv.y, sq_k);
            sq_k = fmaf(kv.z, kv.z, sq_k);
            sq_k = fmaf(kv.w, kv.w, sq_k);
        }
        for (int off = 16; off > 0; off >>= 1) {
            sq_q += __shfl_xor_sync(0xffffffffu, sq_q, off);
            sq_k += __shfl_xor_sync(0xffffffffu, sq_k, off);
        }
        if (lane == 0u) {
            warp_q[warp] = sq_q;
            warp_k[warp] = sq_k;
        }
        __syncthreads();
        if (tid == 0u) {
            float tq = 0.0f, tk = 0.0f;
            for (unsigned int w = 0u; w < 8u; ++w) {
                tq += warp_q[w];
                tk += warp_k[w];
            }
            warp_q[0] = rsqrtf(tq / (float)hidden + eps);
            warp_k[0] = rsqrtf(tk / (float)hidden + eps);
        }
        __syncthreads();
        float inv_q = warp_q[0];
        float inv_k = warp_k[0];

        float dot = 0.0f;
        slot = 0u;
        for (unsigned int idx = tid; idx < n4; idx += 256u, ++slot) {
            float4 qv = qv_reg[slot];
            float4 kv = kv_reg[slot];
            float4 qwv = __ldg(&qw4[idx]);
            float4 kwv = __ldg(&kw4[idx]);
            dot = fmaf(qv.x * inv_q * qwv.x, kv.x * inv_k * kwv.x, dot);
            dot = fmaf(qv.y * inv_q * qwv.y, kv.y * inv_k * kwv.y, dot);
            dot = fmaf(qv.z * inv_q * qwv.z, kv.z * inv_k * kwv.z, dot);
            dot = fmaf(qv.w * inv_q * qwv.w, kv.w * inv_k * kwv.w, dot);
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (lane == 0u) warp_dot[warp] = dot;
        __syncthreads();
        if (tid == 0u) {
            float d = 0.0f;
            for (unsigned int w = 0u; w < 8u; ++w) d += warp_dot[w];
            float scaled = d / sqrtf((float)hidden);
            float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(scaled), 1e-6f)), scaled);
            warp_dot[0] = 1.0f / (1.0f + expf(-signed_sqrt));
        }
        __syncthreads();
        float gate = warp_dot[0];
        slot = 0u;
        for (unsigned int idx = tid; idx < n4; idx += 256u, ++slot) {
            float4 qv = qv_reg[slot];
            float4 vv = __ldg(&v4[idx]);
            h4[idx] = make_float4(
                fmaf(gate, vv.x, qv.x),
                fmaf(gate, vv.y, qv.y),
                fmaf(gate, vv.z, qv.z),
                fmaf(gate, vv.w, qv.w)
            );
        }
        return;
    }

    float sq_q = 0.0f;
    float sq_k = 0.0f;
    for (unsigned int i = tid; i < hidden; i += 256u) {
        float qv = h_stream[i];
        float kv = k_in[i];
        sq_q = fmaf(qv, qv, sq_q);
        sq_k = fmaf(kv, kv, sq_k);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq_q += __shfl_xor_sync(0xffffffffu, sq_q, off);
        sq_k += __shfl_xor_sync(0xffffffffu, sq_k, off);
    }
    if (lane == 0) {
        warp_q[warp] = sq_q;
        warp_k[warp] = sq_k;
    }
    __syncthreads();
    if (tid == 0) {
        float tq = 0.0f, tk = 0.0f;
        for (unsigned int w = 0; w < 8u; ++w) {
            tq += warp_q[w];
            tk += warp_k[w];
        }
        warp_q[0] = rsqrtf(tq / (float)hidden + eps);
        warp_k[0] = rsqrtf(tk / (float)hidden + eps);
    }
    __syncthreads();
    float inv_q = warp_q[0];
    float inv_k = warp_k[0];

    float dot = 0.0f;
    for (unsigned int i = tid; i < hidden; i += 256u) {
        float qn = h_stream[i] * inv_q * qw[i];
        float kn = k_in[i] * inv_k * kw[i];
        dot = fmaf(qn, kn, dot);
    }
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }
    if (lane == 0) warp_dot[warp] = dot;
    __syncthreads();
    if (tid == 0) {
        float d = 0.0f;
        for (unsigned int w = 0; w < 8u; ++w) d += warp_dot[w];
        float scaled = d / sqrtf((float)hidden);
        float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(scaled), 1e-6f)), scaled);
        warp_dot[0] = 1.0f / (1.0f + expf(-signed_sqrt));
    }
    __syncthreads();
    float gate = warp_dot[0];
    for (unsigned int i = tid; i < hidden; i += 256u) {
        h_stream[i] = fmaf(gate, v_in[i], h_stream[i]);
    }
}

// Native Blackwell (sm_121a) `m16n8k32` FP8 E4M3 Tensor Core 2D [32, 32] GEMM.
// Zero FP8->BF16 decode, 128-bit `uint4` coalesced smem loads (48-byte row stride = 0 bank conflicts),
// 32 rows/CTA (1 FP8 row-block), 2 warps = 64 threads, direct register-to-global epilogue.
template <unsigned int NTILES>
__device__ __forceinline__ void ds_fp8_tc_gemm_impl(
    const unsigned char* __restrict__ values,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    unsigned int accumulate
) {
    __shared__ __align__(16) unsigned char smem_w[32][48];
    __shared__ __align__(16) unsigned char smem_x[NTILES * 8u][48];
    __shared__ float smem_xs[NTILES * 8u];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_q = (lane & 3u) << 2;
    unsigned int row_block = blockIdx.x;
    unsigned int row_base = row_block * 32u;
    unsigned int tok_base = blockIdx.y * (NTILES * 8u);
    unsigned int col_blocks = cols >> 5;
    unsigned int rw = tid >> 1;
    unsigned int wh = tid & 1u;
    unsigned int r_ld = row_base + rw;
    unsigned int r0_sm = warp * 16u + g;
    unsigned int r1_sm = r0_sm + 8u;

    float acc0[NTILES], acc1[NTILES], acc2[NTILES], acc3[NTILES];
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        acc0[nt] = 0.0f;
        acc1[nt] = 0.0f;
        acc2[nt] = 0.0f;
        acc3[nt] = 0.0f;
    }

    for (unsigned int b = 0u; b < col_blocks; ++b) {
        uint4 wv = (r_ld < rows)
            ? __ldg(reinterpret_cast<const uint4*>(values + (size_t)r_ld * cols + (size_t)b * 32u + (wh << 4)))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smem_w[rw][wh << 4]) = wv;

        if (tid < NTILES * 16u) {
            unsigned int tx = tid >> 1;
            unsigned int tx_abs = tok_base + tx;
            unsigned int xh = tid & 1u;
            uint4 xv = (tx_abs < batch)
                ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)tx_abs * cols + (size_t)b * 32u + (xh << 4)))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem_x[tx][xh << 4]) = xv;
            if (xh == 0u) {
                smem_xs[tx] = (tx_abs < batch) ? __ldg(&x_scales[(size_t)tx_abs * col_blocks + b]) : 0.0f;
            }
        }
        __syncthreads();

        float ws = ds_e8m0_to_f32(__ldg(&scales[(size_t)row_block * col_blocks + b]));
        unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][k_q]);
        unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][k_q]);
        unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][k_q + 16u]);
        unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][k_q + 16u]);

        #pragma unroll
        for (unsigned int nt = 0u; nt < NTILES; ++nt) {
            unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_x[nt * 8u + g][k_q]);
            unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_x[nt * 8u + g][k_q + 16u]);
            float t0, t1, t2, t3;
            ds_mma_m16n8k32_e4m3(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
            unsigned int te = nt * 8u + ((lane & 3u) << 1);
            float se = ws * smem_xs[te];
            float so = ws * smem_xs[te + 1u];
            acc0[nt] = fmaf(t0, se, acc0[nt]);
            acc1[nt] = fmaf(t1, so, acc1[nt]);
            acc2[nt] = fmaf(t2, se, acc2[nt]);
            acc3[nt] = fmaf(t3, so, acc3[nt]);
        }
        __syncthreads();
    }

    unsigned int r_abs0 = row_base + r0_sm;
    unsigned int r_abs1 = row_base + r1_sm;
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        unsigned int te = tok_base + nt * 8u + ((lane & 3u) << 1);
        unsigned int to = te + 1u;
        if (r_abs0 < rows) {
            if (te < batch) {
                size_t idx = (size_t)te * rows + r_abs0;
                if (accumulate) out[idx] += acc0[nt]; else out[idx] = acc0[nt];
            }
            if (to < batch) {
                size_t idx = (size_t)to * rows + r_abs0;
                if (accumulate) out[idx] += acc1[nt]; else out[idx] = acc1[nt];
            }
        }
        if (r_abs1 < rows) {
            if (te < batch) {
                size_t idx = (size_t)te * rows + r_abs1;
                if (accumulate) out[idx] += acc2[nt]; else out[idx] = acc2[nt];
            }
            if (to < batch) {
                size_t idx = (size_t)to * rows + r_abs1;
                if (accumulate) out[idx] += acc3[nt]; else out[idx] = acc3[nt];
            }
        }
    }
}

__device__ __forceinline__ unsigned int ds_pack4_f32_scales_to_ue8m0(const float4& sf) {
    return ((__float_as_uint(sf.x) >> 23) & 0xffu)
         | (((__float_as_uint(sf.y) >> 23) & 0xffu) << 8)
         | (((__float_as_uint(sf.z) >> 23) & 0xffu) << 16)
         | (((__float_as_uint(sf.w) >> 23) & 0xffu) << 24);
}

// Hardware Blackwell (`sm_121a`) block-scaled FP8 (E4M3) x FP8 (E4M3) -> FP32 MMA (`m16n8k32`, UE8M0 block-32).
__device__ __forceinline__ void ds_mma_mxf8_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
}

// Coalesced `uint4` K=128 + hardware block-scaled `sm_121a` `mxf8f6f4` FP8xFP8 Tensor Core GEMM
// for `1 <= batch <= 8`. Each of 4 warps owns a private `[16][144]` SMEM tile (zero cross-warp
// `__syncthreads()` inside the K loop) and issues 100%-coalesced 128-byte cache-line weight loads.
// Grid: `((rows + 15) / 16, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_fp8_tc_gemm_b8(
    const unsigned char* __restrict__ values,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    unsigned int accumulate
) {
    __shared__ __align__(16) unsigned char smem_w[4][16][144];
    __shared__ float smem_red[4][16][8];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_q = (lane & 3u) << 2;
    unsigned int row_ld = lane >> 3;
    unsigned int col_vec = lane & 7u;
    unsigned int row_base = blockIdx.x * 16u;
    unsigned int row_block = row_base >> 5;
    unsigned int col_blocks = cols >> 5;
    unsigned int r0 = row_base + g;
    unsigned int r1 = r0 + 8u;
    unsigned int te = (lane & 3u) << 1;
    unsigned int to = te + 1u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const unsigned char* sc_ptr = scales + (size_t)row_block * col_blocks;

    if ((col_blocks & 3u) == 0u) {
        unsigned int n_kb4 = col_blocks >> 2;
        const unsigned int* sc_u32 = reinterpret_cast<const unsigned int*>(sc_ptr);
        const float4* xs_f4 = (g < batch) ? reinterpret_cast<const float4*>(x_scales + (size_t)g * col_blocks) : nullptr;
        const unsigned char* xg_ptr = (g < batch) ? (x_e4m3 + (size_t)g * cols) : nullptr;
        for (unsigned int kb4 = warp; kb4 < n_kb4; kb4 += 4u) {
            size_t k_byte = (size_t)kb4 * 128u;
            #pragma unroll
            for (unsigned int rr = 0u; rr < 4u; ++rr) {
                unsigned int rl = rr * 4u + row_ld;
                unsigned int r_abs = row_base + rl;
                uint4 v = (r_abs < rows)
                    ? __ldg(reinterpret_cast<const uint4*>(values + (size_t)r_abs * cols + k_byte) + col_vec)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem_w[warp][rl][col_vec * 16u]) = v;
            }
            __syncwarp();
            unsigned int ws4 = __ldg(&sc_u32[kb4]);
            unsigned int sx4 = xs_f4 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs_f4[kb4])) : 0x7f7f7f7fu;
            #pragma unroll
            for (unsigned int sub = 0u; sub < 4u; ++sub) {
                unsigned int sk = sub * 32u + k_q;
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g][sk]);
                unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g][sk + 16u]);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g + 8u][sk]);
                unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g + 8u][sk + 16u]);
                size_t xk = k_byte + sk;
                unsigned int bx0 = xg_ptr ? __ldg(reinterpret_cast<const unsigned int*>(xg_ptr + xk)) : 0u;
                unsigned int bx1 = xg_ptr ? __ldg(reinterpret_cast<const unsigned int*>(xg_ptr + xk + 16u)) : 0u;
                unsigned int bsh = sub << 3;
                unsigned int sfa = (ws4 >> bsh) & 0xffu;
                unsigned int sfb = (sx4 >> bsh) & 0xffu;
                ds_mma_mxf8_fp8_m16n8k32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, bx0, bx1, sfa, sfb);
            }
            __syncwarp();
        }
    } else {
        const unsigned char* w0_ptr = (r0 < rows) ? (values + (size_t)r0 * cols) : nullptr;
        const unsigned char* w1_ptr = (r1 < rows) ? (values + (size_t)r1 * cols) : nullptr;
        for (unsigned int b = warp; b < col_blocks; b += 4u) {
            size_t coff = (size_t)b * 32u + k_q;
            unsigned int a0 = w0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(w0_ptr + coff)) : 0u;
            unsigned int a2 = w0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(w0_ptr + coff + 16u)) : 0u;
            unsigned int a1 = w1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(w1_ptr + coff)) : 0u;
            unsigned int a3 = w1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(w1_ptr + coff + 16u)) : 0u;
            unsigned int sfa = (unsigned int)__ldg(&sc_ptr[b]);
            unsigned int bx0 = (g < batch) ? __ldg(reinterpret_cast<const unsigned int*>(x_e4m3 + (size_t)g * cols + coff)) : 0u;
            unsigned int bx1 = (g < batch) ? __ldg(reinterpret_cast<const unsigned int*>(x_e4m3 + (size_t)g * cols + coff + 16u)) : 0u;
            unsigned int sfb = (g < batch) ? (unsigned int)ds_f32_pow2_to_ue8m0(__ldg(&x_scales[(size_t)g * col_blocks + b])) : 0x7fu;
            ds_mma_mxf8_fp8_m16n8k32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, bx0, bx1, sfa, sfb);
        }
    }

    smem_red[warp][g][te] = acc0;
    smem_red[warp][g][to] = acc1;
    smem_red[warp][g + 8u][te] = acc2;
    smem_red[warp][g + 8u][to] = acc3;
    __syncthreads();

    unsigned int r = tid >> 3;
    unsigned int t = tid & 7u;
    unsigned int r_abs = row_base + r;
    if (t < batch && r_abs < rows) {
        float sum = smem_red[0][r][t] + smem_red[1][r][t] + smem_red[2][r][t] + smem_red[3][r][t];
        size_t idx = (size_t)t * rows + r_abs;
        if (accumulate) out[idx] += sum; else out[idx] = sum;
    }
}

// Grid: `((rows + 31) / 32, 1, 1)`, Block: `(64, 1, 1)`. Supports `1 <= batch <= 16`.
extern "C" __global__ void ds_fp8_tc_gemm_b16(
    const unsigned char* __restrict__ values,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    unsigned int accumulate
) {
    ds_fp8_tc_gemm_impl<2u>(values, scales, x_e4m3, x_scales, out, rows, cols, batch, accumulate);
}

// Native Blackwell (sm_121a) `m16n8k32` FP8 E4M3 Tensor Core block-diagonal `wo_a`.
// Grid: `((o_groups * o_lora_rank + 31) / 32, 1, 1)`, Block: `(64, 1, 1)`.
template <unsigned int NTILES>
__device__ __forceinline__ void ds_grouped_wo_a_fp8_tc_impl(
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    const unsigned char* __restrict__ wo_a_vals,
    const unsigned char* __restrict__ wo_a_scales,
    float* __restrict__ wo_mid,
    unsigned int o_groups,
    unsigned int group_in,
    unsigned int o_lora_rank,
    unsigned int batch
) {
    __shared__ __align__(16) unsigned char smem_w[32][48];
    __shared__ __align__(16) unsigned char smem_x[NTILES * 8u][48];
    __shared__ float smem_xs[NTILES * 8u];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_q = (lane & 3u) << 2;
    unsigned int row_block = blockIdx.x;
    unsigned int row_base = row_block * 32u;
    unsigned int tok_base = blockIdx.y * (NTILES * 8u);
    unsigned int total_rows = o_groups * o_lora_rank;
    if (row_base >= total_rows) return;
    unsigned int og = row_base / o_lora_rank;
    unsigned int col_blocks = group_in >> 5;
    unsigned int tok_in_stride = o_groups * group_in;
    unsigned int tok_sc_stride = o_groups * col_blocks;
    unsigned int rw = tid >> 1;
    unsigned int wh = tid & 1u;
    unsigned int r_ld = row_base + rw;
    unsigned int r0_sm = warp * 16u + g;
    unsigned int r1_sm = r0_sm + 8u;

    float acc0[NTILES], acc1[NTILES], acc2[NTILES], acc3[NTILES];
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        acc0[nt] = 0.0f;
        acc1[nt] = 0.0f;
        acc2[nt] = 0.0f;
        acc3[nt] = 0.0f;
    }

    for (unsigned int b = 0u; b < col_blocks; ++b) {
        uint4 wv = (r_ld < total_rows)
            ? __ldg(reinterpret_cast<const uint4*>(wo_a_vals + (size_t)r_ld * group_in + (size_t)b * 32u + (wh << 4)))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smem_w[rw][wh << 4]) = wv;

        if (tid < NTILES * 16u) {
            unsigned int tx = tid >> 1;
            unsigned int tx_abs = tok_base + tx;
            unsigned int xh = tid & 1u;
            uint4 xv = (tx_abs < batch)
                ? __ldg(reinterpret_cast<const uint4*>(
                    x_e4m3 + (size_t)tx_abs * tok_in_stride + (size_t)og * group_in + (size_t)b * 32u + (xh << 4)))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem_x[tx][xh << 4]) = xv;
            if (xh == 0u) {
                smem_xs[tx] = (tx_abs < batch)
                    ? __ldg(&x_scales[(size_t)tx_abs * tok_sc_stride + (size_t)og * col_blocks + b])
                    : 0.0f;
            }
        }
        __syncthreads();

        float ws = ds_e8m0_to_f32(__ldg(&wo_a_scales[(size_t)row_block * col_blocks + b]));
        unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][k_q]);
        unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][k_q]);
        unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][k_q + 16u]);
        unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][k_q + 16u]);

        #pragma unroll
        for (unsigned int nt = 0u; nt < NTILES; ++nt) {
            unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_x[nt * 8u + g][k_q]);
            unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_x[nt * 8u + g][k_q + 16u]);
            float t0, t1, t2, t3;
            ds_mma_m16n8k32_e4m3(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
            unsigned int te = nt * 8u + ((lane & 3u) << 1);
            float se = ws * smem_xs[te];
            float so = ws * smem_xs[te + 1u];
            acc0[nt] = fmaf(t0, se, acc0[nt]);
            acc1[nt] = fmaf(t1, so, acc1[nt]);
            acc2[nt] = fmaf(t2, se, acc2[nt]);
            acc3[nt] = fmaf(t3, so, acc3[nt]);
        }
        __syncthreads();
    }

    unsigned int r_abs0 = row_base + r0_sm;
    unsigned int r_abs1 = row_base + r1_sm;
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        unsigned int te = tok_base + nt * 8u + ((lane & 3u) << 1);
        unsigned int to = te + 1u;
        if (r_abs0 < total_rows) {
            if (te < batch) wo_mid[(size_t)te * total_rows + r_abs0] = acc0[nt];
            if (to < batch) wo_mid[(size_t)to * total_rows + r_abs0] = acc1[nt];
        }
        if (r_abs1 < total_rows) {
            if (te < batch) wo_mid[(size_t)te * total_rows + r_abs1] = acc2[nt];
            if (to < batch) wo_mid[(size_t)to * total_rows + r_abs1] = acc3[nt];
        }
    }
}

// Coalesced `uint4` K=128 + hardware block-scaled `sm_121a` `mxf8f6f4` block-diagonal `wo_a`
// for `1 <= batch <= 8`. Grid: `((o_groups * o_lora_rank + 15) / 16, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_grouped_wo_a_fp8_tc_b8(
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    const unsigned char* __restrict__ wo_a_vals,
    const unsigned char* __restrict__ wo_a_scales,
    float* __restrict__ wo_mid,
    unsigned int o_groups,
    unsigned int group_in,
    unsigned int o_lora_rank,
    unsigned int batch
) {
    __shared__ __align__(16) unsigned char smem_w[4][16][144];
    __shared__ float smem_red[4][16][8];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_q = (lane & 3u) << 2;
    unsigned int row_ld = lane >> 3;
    unsigned int col_vec = lane & 7u;
    unsigned int row_base = blockIdx.x * 16u;
    unsigned int total_rows = o_groups * o_lora_rank;
    if (row_base >= total_rows) return;
    unsigned int og = row_base / o_lora_rank;
    unsigned int row_block = row_base >> 5;
    unsigned int col_blocks = group_in >> 5;
    unsigned int tok_in_stride = o_groups * group_in;
    unsigned int tok_sc_stride = o_groups * col_blocks;
    unsigned int r0 = row_base + g;
    unsigned int r1 = r0 + 8u;
    unsigned int te = (lane & 3u) << 1;
    unsigned int to = te + 1u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const unsigned char* sc_ptr = wo_a_scales + (size_t)row_block * col_blocks;
    size_t x_g_base = (size_t)g * tok_in_stride + (size_t)og * group_in;
    size_t xs_g_base = (size_t)g * tok_sc_stride + (size_t)og * col_blocks;

    if ((col_blocks & 3u) == 0u) {
        unsigned int n_kb4 = col_blocks >> 2;
        const unsigned int* sc_u32 = reinterpret_cast<const unsigned int*>(sc_ptr);
        const float4* xs_f4 = (g < batch) ? reinterpret_cast<const float4*>(x_scales + xs_g_base) : nullptr;
        const unsigned char* xg_ptr = (g < batch) ? (x_e4m3 + x_g_base) : nullptr;
        for (unsigned int kb4 = warp; kb4 < n_kb4; kb4 += 4u) {
            size_t k_byte = (size_t)kb4 * 128u;
            #pragma unroll
            for (unsigned int rr = 0u; rr < 4u; ++rr) {
                unsigned int rl = rr * 4u + row_ld;
                unsigned int r_abs = row_base + rl;
                uint4 v = (r_abs < total_rows)
                    ? __ldg(reinterpret_cast<const uint4*>(wo_a_vals + (size_t)r_abs * group_in + k_byte) + col_vec)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem_w[warp][rl][col_vec * 16u]) = v;
            }
            __syncwarp();
            unsigned int ws4 = __ldg(&sc_u32[kb4]);
            unsigned int sx4 = xs_f4 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs_f4[kb4])) : 0x7f7f7f7fu;
            #pragma unroll
            for (unsigned int sub = 0u; sub < 4u; ++sub) {
                unsigned int sk = sub * 32u + k_q;
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g][sk]);
                unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g][sk + 16u]);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g + 8u][sk]);
                unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g + 8u][sk + 16u]);
                size_t xk = k_byte + sk;
                unsigned int bx0 = xg_ptr ? __ldg(reinterpret_cast<const unsigned int*>(xg_ptr + xk)) : 0u;
                unsigned int bx1 = xg_ptr ? __ldg(reinterpret_cast<const unsigned int*>(xg_ptr + xk + 16u)) : 0u;
                unsigned int bsh = sub << 3;
                unsigned int sfa = (ws4 >> bsh) & 0xffu;
                unsigned int sfb = (sx4 >> bsh) & 0xffu;
                ds_mma_mxf8_fp8_m16n8k32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, bx0, bx1, sfa, sfb);
            }
            __syncwarp();
        }
    } else {
        const unsigned char* w0_ptr = (r0 < total_rows) ? (wo_a_vals + (size_t)r0 * group_in) : nullptr;
        const unsigned char* w1_ptr = (r1 < total_rows) ? (wo_a_vals + (size_t)r1 * group_in) : nullptr;
        for (unsigned int b = warp; b < col_blocks; b += 4u) {
            size_t coff = (size_t)b * 32u + k_q;
            unsigned int a0 = w0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(w0_ptr + coff)) : 0u;
            unsigned int a2 = w0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(w0_ptr + coff + 16u)) : 0u;
            unsigned int a1 = w1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(w1_ptr + coff)) : 0u;
            unsigned int a3 = w1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(w1_ptr + coff + 16u)) : 0u;
            unsigned int sfa = (unsigned int)__ldg(&sc_ptr[b]);
            unsigned int bx0 = (g < batch) ? __ldg(reinterpret_cast<const unsigned int*>(x_e4m3 + x_g_base + coff)) : 0u;
            unsigned int bx1 = (g < batch) ? __ldg(reinterpret_cast<const unsigned int*>(x_e4m3 + x_g_base + coff + 16u)) : 0u;
            unsigned int sfb = (g < batch) ? (unsigned int)ds_f32_pow2_to_ue8m0(__ldg(&x_scales[xs_g_base + b])) : 0x7fu;
            ds_mma_mxf8_fp8_m16n8k32(acc0, acc1, acc2, acc3, a0, a1, a2, a3, bx0, bx1, sfa, sfb);
        }
    }

    smem_red[warp][g][te] = acc0;
    smem_red[warp][g][to] = acc1;
    smem_red[warp][g + 8u][te] = acc2;
    smem_red[warp][g + 8u][to] = acc3;
    __syncthreads();

    unsigned int r = tid >> 3;
    unsigned int t = tid & 7u;
    unsigned int r_abs = row_base + r;
    if (t < batch && r_abs < total_rows) {
        wo_mid[(size_t)t * total_rows + r_abs] =
            smem_red[0][r][t] + smem_red[1][r][t] + smem_red[2][r][t] + smem_red[3][r][t];
    }
}

extern "C" __global__ void ds_grouped_wo_a_fp8_tc_b16(
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    const unsigned char* __restrict__ wo_a_vals,
    const unsigned char* __restrict__ wo_a_scales,
    float* __restrict__ wo_mid,
    unsigned int o_groups,
    unsigned int group_in,
    unsigned int o_lora_rank,
    unsigned int batch
) {
    ds_grouped_wo_a_fp8_tc_impl<2u>(x_e4m3, x_scales, wo_a_vals, wo_a_scales, wo_mid, o_groups, group_in, o_lora_rank, batch);
}

// Zero-barrier Direct Split-K Blackwell (`sm_121a`) `m16n8k32` FP8 E4M3 Tensor Core fused
// gate + up + clamped SwiGLU (`w1` and `w3` share `x_e4m3`/`x_scales` reads in registers).
// Grid: `((inter + 15) / 16, ceil(batch / (NTILES * 8)), 1)`, Block: `(128, 1, 1)`.
template <unsigned int NTILES>
__device__ __forceinline__ void ds_fp8_tc_gate_up_silu_impl(
    const unsigned char* __restrict__ w1_vals,
    const unsigned char* __restrict__ w1_scales,
    const unsigned char* __restrict__ w3_vals,
    const unsigned char* __restrict__ w3_scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int inter,
    unsigned int hidden,
    unsigned int batch,
    float limit
) {
    __shared__ float smem_g[4][16][NTILES * 8u];
    __shared__ float smem_u[4][16][NTILES * 8u];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_q = (lane & 3u) << 2;
    unsigned int row_base = blockIdx.x * 16u;
    unsigned int row_block = row_base >> 5;
    unsigned int tok_base = blockIdx.y * (NTILES * 8u);
    unsigned int col_blocks = hidden >> 5;
    unsigned int r0 = row_base + g;
    unsigned int r1 = r0 + 8u;
    unsigned int te_local = (lane & 3u) << 1;
    unsigned int to_local = te_local + 1u;

    float ag0[NTILES], ag1[NTILES], ag2[NTILES], ag3[NTILES];
    float au0[NTILES], au1[NTILES], au2[NTILES], au3[NTILES];
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        ag0[nt] = 0.0f; ag1[nt] = 0.0f; ag2[nt] = 0.0f; ag3[nt] = 0.0f;
        au0[nt] = 0.0f; au1[nt] = 0.0f; au2[nt] = 0.0f; au3[nt] = 0.0f;
    }

    const unsigned char* g0_ptr = (r0 < inter) ? (w1_vals + (size_t)r0 * hidden) : nullptr;
    const unsigned char* g1_ptr = (r1 < inter) ? (w1_vals + (size_t)r1 * hidden) : nullptr;
    const unsigned char* u0_ptr = (r0 < inter) ? (w3_vals + (size_t)r0 * hidden) : nullptr;
    const unsigned char* u1_ptr = (r1 < inter) ? (w3_vals + (size_t)r1 * hidden) : nullptr;
    const unsigned char* gs_ptr = w1_scales + (size_t)row_block * col_blocks;
    const unsigned char* us_ptr = w3_scales + (size_t)row_block * col_blocks;

    for (unsigned int b = warp; b < col_blocks; b += 4u) {
        size_t c = (size_t)b * 32u + k_q;
        unsigned int ga0 = g0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(g0_ptr + c)) : 0u;
        unsigned int ga2 = g0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(g0_ptr + c + 16u)) : 0u;
        unsigned int ga1 = g1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(g1_ptr + c)) : 0u;
        unsigned int ga3 = g1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(g1_ptr + c + 16u)) : 0u;
        float wsg = ds_e8m0_to_f32(__ldg(&gs_ptr[b]));

        unsigned int ua0 = u0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(u0_ptr + c)) : 0u;
        unsigned int ua2 = u0_ptr ? __ldg(reinterpret_cast<const unsigned int*>(u0_ptr + c + 16u)) : 0u;
        unsigned int ua1 = u1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(u1_ptr + c)) : 0u;
        unsigned int ua3 = u1_ptr ? __ldg(reinterpret_cast<const unsigned int*>(u1_ptr + c + 16u)) : 0u;
        float wsu = ds_e8m0_to_f32(__ldg(&us_ptr[b]));

        #pragma unroll
        for (unsigned int nt = 0u; nt < NTILES; ++nt) {
            unsigned int tg = tok_base + nt * 8u + g;
            unsigned int te = tok_base + nt * 8u + te_local;
            unsigned int to = tok_base + nt * 8u + to_local;
            unsigned int bx0 = (tg < batch) ? __ldg(reinterpret_cast<const unsigned int*>(x_e4m3 + (size_t)tg * hidden + c)) : 0u;
            unsigned int bx1 = (tg < batch) ? __ldg(reinterpret_cast<const unsigned int*>(x_e4m3 + (size_t)tg * hidden + c + 16u)) : 0u;
            float xse = (te < batch) ? __ldg(&x_scales[(size_t)te * col_blocks + b]) : 0.0f;
            float xso = (to < batch) ? __ldg(&x_scales[(size_t)to * col_blocks + b]) : 0.0f;

            float t0, t1, t2, t3;
            ds_mma_m16n8k32_e4m3(t0, t1, t2, t3, ga0, ga1, ga2, ga3, bx0, bx1);
            ag0[nt] = fmaf(t0, wsg * xse, ag0[nt]);
            ag1[nt] = fmaf(t1, wsg * xso, ag1[nt]);
            ag2[nt] = fmaf(t2, wsg * xse, ag2[nt]);
            ag3[nt] = fmaf(t3, wsg * xso, ag3[nt]);

            ds_mma_m16n8k32_e4m3(t0, t1, t2, t3, ua0, ua1, ua2, ua3, bx0, bx1);
            au0[nt] = fmaf(t0, wsu * xse, au0[nt]);
            au1[nt] = fmaf(t1, wsu * xso, au1[nt]);
            au2[nt] = fmaf(t2, wsu * xse, au2[nt]);
            au3[nt] = fmaf(t3, wsu * xso, au3[nt]);
        }
    }

    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        smem_g[warp][g][nt * 8u + te_local] = ag0[nt];
        smem_g[warp][g][nt * 8u + to_local] = ag1[nt];
        smem_g[warp][g + 8u][nt * 8u + te_local] = ag2[nt];
        smem_g[warp][g + 8u][nt * 8u + to_local] = ag3[nt];
        smem_u[warp][g][nt * 8u + te_local] = au0[nt];
        smem_u[warp][g][nt * 8u + to_local] = au1[nt];
        smem_u[warp][g + 8u][nt * 8u + te_local] = au2[nt];
        smem_u[warp][g + 8u][nt * 8u + to_local] = au3[nt];
    }
    __syncthreads();

    unsigned int total_out = 16u * NTILES * 8u;
    for (unsigned int idx = tid; idx < total_out; idx += 128u) {
        unsigned int r = idx / (NTILES * 8u);
        unsigned int t_loc = idx % (NTILES * 8u);
        unsigned int r_abs = row_base + r;
        unsigned int t_abs = tok_base + t_loc;
        if (t_abs < batch && r_abs < inter) {
            float gv = smem_g[0][r][t_loc] + smem_g[1][r][t_loc] + smem_g[2][r][t_loc] + smem_g[3][r][t_loc];
            float uv = smem_u[0][r][t_loc] + smem_u[1][r][t_loc] + smem_u[2][r][t_loc] + smem_u[3][r][t_loc];
            gv = fminf(gv, limit);
            uv = fmaxf(-limit, fminf(uv, limit));
            float silu = gv / (1.0f + expf(-gv));
            out[(size_t)t_abs * inter + r_abs] = silu * uv;
        }
    }
}

extern "C" __global__ void ds_fp8_tc_gate_up_silu_b8(
    const unsigned char* __restrict__ w1_vals,
    const unsigned char* __restrict__ w1_scales,
    const unsigned char* __restrict__ w3_vals,
    const unsigned char* __restrict__ w3_scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int inter,
    unsigned int hidden,
    unsigned int batch,
    float limit
) {
    unsigned int col_blocks = hidden >> 5;
    if ((col_blocks & 3u) != 0u) {
        ds_fp8_tc_gate_up_silu_impl<1u>(w1_vals, w1_scales, w3_vals, w3_scales, x_e4m3, x_scales, out, inter, hidden, batch, limit);
        return;
    }
    __shared__ __align__(16) unsigned char smem_w[4][16][144];
    __shared__ float smem_g[4][16][8];
    __shared__ float smem_u[4][16][8];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_q = (lane & 3u) << 2;
    unsigned int row_ld = lane >> 3;
    unsigned int col_vec = lane & 7u;
    unsigned int row_base = blockIdx.x * 16u;
    unsigned int row_block = row_base >> 5;
    unsigned int te = (lane & 3u) << 1;
    unsigned int to = te + 1u;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

    unsigned int n_kb4 = col_blocks >> 2;
    const unsigned int* gs_u32 = reinterpret_cast<const unsigned int*>(w1_scales + (size_t)row_block * col_blocks);
    const unsigned int* us_u32 = reinterpret_cast<const unsigned int*>(w3_scales + (size_t)row_block * col_blocks);
    const float4* xs_f4 = (g < batch) ? reinterpret_cast<const float4*>(x_scales + (size_t)g * col_blocks) : nullptr;
    const unsigned char* xg_ptr = (g < batch) ? (x_e4m3 + (size_t)g * hidden) : nullptr;

    for (unsigned int kb4 = warp; kb4 < n_kb4; kb4 += 4u) {
        size_t k_byte = (size_t)kb4 * 128u;
        unsigned int sx4 = xs_f4 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs_f4[kb4])) : 0x7f7f7f7fu;
        unsigned int bx0[4], bx1[4];
        #pragma unroll
        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            size_t xk = k_byte + sub * 32u + k_q;
            bx0[sub] = xg_ptr ? __ldg(reinterpret_cast<const unsigned int*>(xg_ptr + xk)) : 0u;
            bx1[sub] = xg_ptr ? __ldg(reinterpret_cast<const unsigned int*>(xg_ptr + xk + 16u)) : 0u;
        }

        // Gate projection `w1`.
        #pragma unroll
        for (unsigned int rr = 0u; rr < 4u; ++rr) {
            unsigned int rl = rr * 4u + row_ld;
            unsigned int r_abs = row_base + rl;
            uint4 v = (r_abs < inter)
                ? __ldg(reinterpret_cast<const uint4*>(w1_vals + (size_t)r_abs * hidden + k_byte) + col_vec)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem_w[warp][rl][col_vec * 16u]) = v;
        }
        __syncwarp();
        unsigned int wsg4 = __ldg(&gs_u32[kb4]);
        #pragma unroll
        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            unsigned int sk = sub * 32u + k_q;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g][sk]);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g][sk + 16u]);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g + 8u][sk]);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g + 8u][sk + 16u]);
            unsigned int bsh = sub << 3;
            ds_mma_mxf8_fp8_m16n8k32(ag0, ag1, ag2, ag3, a0, a1, a2, a3, bx0[sub], bx1[sub], (wsg4 >> bsh) & 0xffu, (sx4 >> bsh) & 0xffu);
        }
        __syncwarp();

        // Up projection `w3`, reusing `bx0/bx1/sx4`.
        #pragma unroll
        for (unsigned int rr = 0u; rr < 4u; ++rr) {
            unsigned int rl = rr * 4u + row_ld;
            unsigned int r_abs = row_base + rl;
            uint4 v = (r_abs < inter)
                ? __ldg(reinterpret_cast<const uint4*>(w3_vals + (size_t)r_abs * hidden + k_byte) + col_vec)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem_w[warp][rl][col_vec * 16u]) = v;
        }
        __syncwarp();
        unsigned int wsu4 = __ldg(&us_u32[kb4]);
        #pragma unroll
        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            unsigned int sk = sub * 32u + k_q;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g][sk]);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g][sk + 16u]);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g + 8u][sk]);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_w[warp][g + 8u][sk + 16u]);
            unsigned int bsh = sub << 3;
            ds_mma_mxf8_fp8_m16n8k32(au0, au1, au2, au3, a0, a1, a2, a3, bx0[sub], bx1[sub], (wsu4 >> bsh) & 0xffu, (sx4 >> bsh) & 0xffu);
        }
        __syncwarp();
    }

    smem_g[warp][g][te] = ag0;
    smem_g[warp][g][to] = ag1;
    smem_g[warp][g + 8u][te] = ag2;
    smem_g[warp][g + 8u][to] = ag3;
    smem_u[warp][g][te] = au0;
    smem_u[warp][g][to] = au1;
    smem_u[warp][g + 8u][te] = au2;
    smem_u[warp][g + 8u][to] = au3;
    __syncthreads();

    unsigned int r = tid >> 3;
    unsigned int t_loc = tid & 7u;
    unsigned int r_abs = row_base + r;
    if (t_loc < batch && r_abs < inter) {
        float gv = smem_g[0][r][t_loc] + smem_g[1][r][t_loc] + smem_g[2][r][t_loc] + smem_g[3][r][t_loc];
        float uv = smem_u[0][r][t_loc] + smem_u[1][r][t_loc] + smem_u[2][r][t_loc] + smem_u[3][r][t_loc];
        gv = fminf(gv, limit);
        uv = fmaxf(-limit, fminf(uv, limit));
        float silu = gv / (1.0f + expf(-gv));
        out[(size_t)t_loc * inter + r_abs] = silu * uv;
    }
}

extern "C" __global__ void ds_fp8_tc_gate_up_silu_b16(
    const unsigned char* __restrict__ w1_vals,
    const unsigned char* __restrict__ w1_scales,
    const unsigned char* __restrict__ w3_vals,
    const unsigned char* __restrict__ w3_scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int inter,
    unsigned int hidden,
    unsigned int batch,
    float limit
) {
    ds_fp8_tc_gate_up_silu_impl<2u>(w1_vals, w1_scales, w3_vals, w3_scales, x_e4m3, x_scales, out, inter, hidden, batch, limit);
}

// Blackwell (sm_121a) BF16 Tensor Core (`nvcuda::wmma` 16x16x16) 2D [32, 32] FP8 + UE8M0 GEMM
// for batched prefill & verify (`1 <= batch <= 16`). Uses K=64 tiles with 128-bit `uint4` weight
// loads (2x fewer barriers and 4x fewer load instructions than K=32 scalar loads). Both FP8 E4M3 *
// UE8M0 weights and activations have <= 3 mantissa bits, so BF16 (7 mantissa bits) is lossless.
// Covers 64 rows (2 FP8 row-blocks) x 16 tokens per CTA using 4 warps (128 threads).
// Grid: `((rows + 63) / 64, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_fp8_block2d_gemm(
    const unsigned char* values,
    const unsigned char* scales,
    const float* x_q,
    float* out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    unsigned int accumulate
) {
    using namespace nvcuda;
    __shared__ __align__(32) __nv_bfloat16 smem_w[64][72];
    __shared__ __align__(32) __nv_bfloat16 smem_x[16][72];
    __shared__ __align__(32) float smem_c[4][256];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int row_base = blockIdx.x * 64u;
    unsigned int col_blocks = cols >> 5;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (unsigned int b = 0; b < col_blocks; b += 2u) {
        // 1. Coalesced 2-float4/thread load of X[16][64] -> BF16 (exact for FP8 E4M3*UE8M0).
        #pragma unroll
        for (unsigned int iter = 0; iter < 2u; ++iter) {
            unsigned int idx = tid + iter * 128u;
            unsigned int tx_ld = idx >> 4;   // 0..15
            unsigned int x_vec = idx & 15u;  // 0..15 (float4 each -> 64 cols)
            unsigned int c0 = x_vec << 2;
            if (tx_ld < batch && (b + (x_vec >> 3)) < col_blocks) {
                const float4* xp = reinterpret_cast<const float4*>(x_q + (size_t)tx_ld * cols + (size_t)b * 32u);
                float4 v = __ldg(&xp[x_vec]);
                smem_x[tx_ld][c0 + 0u] = __float2bfloat16(v.x);
                smem_x[tx_ld][c0 + 1u] = __float2bfloat16(v.y);
                smem_x[tx_ld][c0 + 2u] = __float2bfloat16(v.z);
                smem_x[tx_ld][c0 + 3u] = __float2bfloat16(v.w);
            } else {
                __nv_bfloat16 z = __float2bfloat16(0.0f);
                smem_x[tx_ld][c0 + 0u] = z;
                smem_x[tx_ld][c0 + 1u] = z;
                smem_x[tx_ld][c0 + 2u] = z;
                smem_x[tx_ld][c0 + 3u] = z;
            }
        }
        // 2. Coalesced 2-uint4/thread load + decode of W[64][64] FP8 -> BF16 (exact).
        #pragma unroll
        for (unsigned int iter = 0; iter < 2u; ++iter) {
            unsigned int idx = tid + iter * 128u; // 0..255 (64 rows * 4 uint4 words)
            unsigned int rw = idx >> 2;           // 0..63
            unsigned int q = idx & 3u;            // 0..3 (16 FP8 each -> 64 cols)
            unsigned int r_abs = row_base + rw;
            unsigned int b_sub = b + (q >> 1);
            unsigned int c0 = q << 4;
            if (r_abs < rows && b_sub < col_blocks) {
                unsigned int rb = r_abs >> 5;
                float ws = ds_e8m0_to_f32(__ldg(&scales[(size_t)rb * col_blocks + b_sub]));
                const uint4* wp = reinterpret_cast<const uint4*>(
                    values + (size_t)r_abs * cols + (size_t)b * 32u
                );
                uint4 v = __ldg(&wp[q]);
                unsigned int words[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (unsigned int wi = 0u; wi < 4u; ++wi) {
                    float2 p0, p1;
                    ds_decode_e4m3x4(words[wi], p0, p1);
                    smem_w[rw][c0 + wi * 4u + 0u] = __float2bfloat16(p0.x * ws);
                    smem_w[rw][c0 + wi * 4u + 1u] = __float2bfloat16(p0.y * ws);
                    smem_w[rw][c0 + wi * 4u + 2u] = __float2bfloat16(p1.x * ws);
                    smem_w[rw][c0 + wi * 4u + 3u] = __float2bfloat16(p1.y * ws);
                }
            } else {
                __nv_bfloat16 z = __float2bfloat16(0.0f);
                #pragma unroll
                for (unsigned int j = 0u; j < 16u; ++j) smem_w[rw][c0 + j] = z;
            }
        }
        __syncthreads();

        // 3. Four Tensor Core m16n16k16 ops (k = 0, 16, 32, 48).
        #pragma unroll
        for (unsigned int k = 0; k < 64u; k += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &smem_w[warp * 16u][k], 72);
            wmma::load_matrix_sync(b_frag, &smem_x[0][k], 72);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        __syncthreads();
    }

    // Store col-major [16 rows x 16 toks] so `smem_c[warp][tok * 16 + r]` writes coalesced to `out[tok, row]`.
    wmma::store_matrix_sync(smem_c[warp], acc, 16, wmma::mem_col_major);
    __syncwarp();
    #pragma unroll
    for (unsigned int i = 0; i < 8u; ++i) {
        unsigned int at = lane + i * 32u; // 0..255
        unsigned int tok = at >> 4;       // 0..15
        unsigned int r_off = at & 15u;    // 0..15
        unsigned int r_abs = row_base + warp * 16u + r_off;
        if (tok < batch && r_abs < rows) {
            size_t idx = (size_t)tok * rows + r_abs;
            if (accumulate) out[idx] += smem_c[warp][at];
            else out[idx] = smem_c[warp][at];
        }
    }
}

// 4-warp `uint4` register-tiled 2D [32, 32] FP8 GEMM for small-row / small-batch (`1 <= batch <= 8`).
// Launches 4 rows/CTA (16x more CTAs than 64-row wmma on narrow matrices like `wkv [512, 5120]`),
// loading each FP8 weight ONCE per 32-col block and decoding ONCE across all `batch` tokens.
// Grid: `((rows + 3) / 4, 1, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_fp8_block2d_small_batch(
    const unsigned char* __restrict__ values,
    const unsigned char* __restrict__ scales,
    const float* __restrict__ x_q,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    unsigned int accumulate
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    unsigned int lane = threadIdx.x;
    unsigned int col_blocks = cols >> 5;
    unsigned int row_block = row >> 5;
    const uint4* row_vals = reinterpret_cast<const uint4*>(values + (size_t)row * cols);
    const unsigned char* row_scales = scales + (size_t)row_block * col_blocks;

    float acc[8];
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; ++t) acc[t] = 0.0f;

    for (unsigned int b = lane; b < col_blocks; b += 32u) {
        float ws = ds_e8m0_to_f32(__ldg(&row_scales[b]));
        uint4 v0 = __ldg(&row_vals[b << 1]);
        uint4 v1 = __ldg(&row_vals[(b << 1) + 1]);
        unsigned int words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float sub[8];
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; ++t) sub[t] = 0.0f;
        #pragma unroll
        for (unsigned int wi = 0u; wi < 8u; ++wi) {
            float2 p0, p1;
            ds_decode_e4m3x4(words[wi], p0, p1);
            unsigned int x_off = (b << 3) + wi;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; ++t) {
                if (t < batch) {
                    const float4* x4 = reinterpret_cast<const float4*>(x_q + (size_t)t * cols);
                    float4 xv = __ldg(&x4[x_off]);
                    sub[t] = fmaf(p0.x, xv.x, sub[t]);
                    sub[t] = fmaf(p0.y, xv.y, sub[t]);
                    sub[t] = fmaf(p1.x, xv.z, sub[t]);
                    sub[t] = fmaf(p1.y, xv.w, sub[t]);
                }
            }
        }
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; ++t) {
            if (t < batch) acc[t] = fmaf(sub[t], ws, acc[t]);
        }
    }
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; ++t) {
        if (t < batch) {
            float a = acc[t];
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0u) {
                size_t idx = (size_t)t * rows + row;
                if (accumulate) out[idx] += a;
                else out[idx] = a;
            }
        }
    }
}

// 4-warp `uint4` register-tiled BF16 GEMM for small-batch (`1 <= batch <= 8`, `cols % 8 == 0`).
// Saturates all 48 GB10 SMs on both narrow (`gate`, `weights_proj`, `compressor`) and wide (`lm_head`) matrices.
// Grid: `((rows + 3) / 4, 1, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_bf16_small_batch(
    const unsigned short* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    unsigned int accumulate
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    unsigned int lane = threadIdx.x;
    unsigned int chunks = cols >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight + (size_t)row * cols);

    float acc[8];
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; ++t) acc[t] = 0.0f;

    for (unsigned int c = lane; c < chunks; c += 32u) {
        uint4 wv = __ldg(&w4[c]);
        float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; ++t) {
            if (t < batch) {
                const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t * cols);
                float4 xa = __ldg(&x4[c << 1]);
                float4 xb = __ldg(&x4[(c << 1) + 1]);
                acc[t] = fmaf(w0, xa.x, acc[t]);
                acc[t] = fmaf(w1, xa.y, acc[t]);
                acc[t] = fmaf(w2, xa.z, acc[t]);
                acc[t] = fmaf(w3, xa.w, acc[t]);
                acc[t] = fmaf(w4f, xb.x, acc[t]);
                acc[t] = fmaf(w5, xb.y, acc[t]);
                acc[t] = fmaf(w6, xb.z, acc[t]);
                acc[t] = fmaf(w7, xb.w, acc[t]);
            }
        }
    }
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; ++t) {
        if (t < batch) {
            float a = acc[t];
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0u) {
                size_t idx = (size_t)t * rows + row;
                if (accumulate) out[idx] += a;
                else out[idx] = a;
            }
        }
    }
}

// 4-warp `uint4` register-tiled BF16 GEMM for medium small-batch (`9 <= batch <= 16`, `cols % 8 == 0`).
// Streams each weight row once across all `batch` tokens for 15-token speculative verification.
// Grid: `((rows + 3) / 4, 1, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_bf16_small_batch_b16(
    const unsigned short* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    unsigned int accumulate
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= rows) return;
    unsigned int lane = threadIdx.x;
    unsigned int chunks = cols >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight + (size_t)row * cols);

    float acc[16];
    #pragma unroll
    for (unsigned int t = 0u; t < 16u; ++t) acc[t] = 0.0f;

    for (unsigned int c = lane; c < chunks; c += 32u) {
        uint4 wv = __ldg(&w4[c]);
        float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
        #pragma unroll
        for (unsigned int t = 0u; t < 16u; ++t) {
            if (t < batch) {
                const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t * cols);
                float4 xa = __ldg(&x4[c << 1]);
                float4 xb = __ldg(&x4[(c << 1) + 1]);
                acc[t] = fmaf(w0, xa.x, acc[t]);
                acc[t] = fmaf(w1, xa.y, acc[t]);
                acc[t] = fmaf(w2, xa.z, acc[t]);
                acc[t] = fmaf(w3, xa.w, acc[t]);
                acc[t] = fmaf(w4f, xb.x, acc[t]);
                acc[t] = fmaf(w5, xb.y, acc[t]);
                acc[t] = fmaf(w6, xb.z, acc[t]);
                acc[t] = fmaf(w7, xb.w, acc[t]);
            }
        }
    }
    #pragma unroll
    for (unsigned int t = 0u; t < 16u; ++t) {
        if (t < batch) {
            float a = acc[t];
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0u) {
                size_t idx = (size_t)t * rows + row;
                if (accumulate) out[idx] += a;
                else out[idx] = a;
            }
        }
    }
}

// 4-warp `uint4` fused 2D FP8 `w1` (gate) + `w3` (up) + clamped SwiGLU for small-batch (`1 <= batch <= 8`).
// Grid: `((rows + 3) / 4, 1, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_fp8_gate_up_silu_small_batch(
    const unsigned char* __restrict__ w1_vals,
    const unsigned char* __restrict__ w1_scales,
    const unsigned char* __restrict__ w3_vals,
    const unsigned char* __restrict__ w3_scales,
    const float* __restrict__ x_q,
    float* __restrict__ out,
    unsigned int inter,
    unsigned int hidden,
    unsigned int batch,
    float limit
) {
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= inter) return;
    unsigned int lane = threadIdx.x;
    unsigned int col_blocks = hidden >> 5;
    unsigned int row_block = row >> 5;
    const uint4* r1v = reinterpret_cast<const uint4*>(w1_vals + (size_t)row * hidden);
    const unsigned char* r1s = w1_scales + (size_t)row_block * col_blocks;
    const uint4* r3v = reinterpret_cast<const uint4*>(w3_vals + (size_t)row * hidden);
    const unsigned char* r3s = w3_scales + (size_t)row_block * col_blocks;

    float acc_g[8], acc_u[8];
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; ++t) {
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
    }

    for (unsigned int b = lane; b < col_blocks; b += 32u) {
        float s1 = ds_e8m0_to_f32(__ldg(&r1s[b]));
        float s3 = ds_e8m0_to_f32(__ldg(&r3s[b]));
        uint4 a0 = __ldg(&r1v[b << 1]), a1 = __ldg(&r1v[(b << 1) + 1]);
        uint4 b0 = __ldg(&r3v[b << 1]), b1 = __ldg(&r3v[(b << 1) + 1]);
        unsigned int w1[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        unsigned int w3[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        float sg[8], su[8];
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; ++t) {
            sg[t] = 0.0f;
            su[t] = 0.0f;
        }
        #pragma unroll
        for (unsigned int wi = 0u; wi < 8u; ++wi) {
            float2 p0, p1, q0, q1;
            ds_decode_e4m3x4(w1[wi], p0, p1);
            ds_decode_e4m3x4(w3[wi], q0, q1);
            unsigned int x_off = (b << 3) + wi;
            #pragma unroll
            for (unsigned int t = 0u; t < 8u; ++t) {
                if (t < batch) {
                    const float4* x4 = reinterpret_cast<const float4*>(x_q + (size_t)t * hidden);
                    float4 xv = __ldg(&x4[x_off]);
                    sg[t] = fmaf(p0.x, xv.x, sg[t]);
                    sg[t] = fmaf(p0.y, xv.y, sg[t]);
                    sg[t] = fmaf(p1.x, xv.z, sg[t]);
                    sg[t] = fmaf(p1.y, xv.w, sg[t]);
                    su[t] = fmaf(q0.x, xv.x, su[t]);
                    su[t] = fmaf(q0.y, xv.y, su[t]);
                    su[t] = fmaf(q1.x, xv.z, su[t]);
                    su[t] = fmaf(q1.y, xv.w, su[t]);
                }
            }
        }
        #pragma unroll
        for (unsigned int t = 0u; t < 8u; ++t) {
            if (t < batch) {
                acc_g[t] = fmaf(sg[t], s1, acc_g[t]);
                acc_u[t] = fmaf(su[t], s3, acc_u[t]);
            }
        }
    }
    #pragma unroll
    for (unsigned int t = 0u; t < 8u; ++t) {
        if (t < batch) {
            float ag = acc_g[t], au = acc_u[t];
            for (int off = 16; off > 0; off >>= 1) {
                ag += __shfl_xor_sync(0xffffffffu, ag, off);
                au += __shfl_xor_sync(0xffffffffu, au, off);
            }
            if (lane == 0u) {
                float gv = fminf(ag, limit);
                float uv = fmaxf(-limit, fminf(au, limit));
                out[(size_t)t * inter + row] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    }
}

// Shared-memory 32x16 tiled BF16 GEMM for prefill (multi-tile `blockIdx.y`, `cols % 32 == 0`).
// Grid: `((rows + 31) / 32, (batch + 15) / 16, 1)`, Block: `(16, 16, 1)`.
extern "C" __global__ void ds_bf16_gemm(
    const unsigned short* weight,
    const float* x,
    float* out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    unsigned int accumulate
) {
    __shared__ float smem_w[32][33];
    __shared__ float smem_x[16][33];

    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;
    unsigned int tid = ty * 16u + tx;
    unsigned int row_base = blockIdx.x * 32u;
    unsigned int tok_base = blockIdx.y * 16u;
    unsigned int col_blocks = cols >> 5;

    unsigned int tx_ld = tid >> 3;
    unsigned int x_vec = tid & 7u;
    unsigned int rw_lo = tid >> 4;     // 0..15 (load 2 rows per thread: rw_lo and rw_lo + 16)
    unsigned int w_pair = tid & 15u;   // 0..15 (1 uint32 = 2 BF16 each -> 32 cols)

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (unsigned int b = 0; b < col_blocks; ++b) {
        if (tid < 128u) {
            unsigned int c0 = x_vec << 2;
            unsigned int tx_abs = tok_base + tx_ld;
            if (tx_abs < batch) {
                const float4* xp = reinterpret_cast<const float4*>(x + (size_t)tx_abs * cols + (size_t)b * 32u);
                float4 v = __ldg(&xp[x_vec]);
                smem_x[tx_ld][c0 + 0u] = v.x;
                smem_x[tx_ld][c0 + 1u] = v.y;
                smem_x[tx_ld][c0 + 2u] = v.z;
                smem_x[tx_ld][c0 + 3u] = v.w;
            } else {
                smem_x[tx_ld][c0 + 0u] = 0.0f;
                smem_x[tx_ld][c0 + 1u] = 0.0f;
                smem_x[tx_ld][c0 + 2u] = 0.0f;
                smem_x[tx_ld][c0 + 3u] = 0.0f;
            }
        }
        unsigned int c_bf = w_pair << 1;
        unsigned int r0_ld = row_base + rw_lo;
        if (r0_ld < rows) {
            const unsigned int* wp = reinterpret_cast<const unsigned int*>(
                weight + (size_t)r0_ld * cols + (size_t)b * 32u
            );
            unsigned int wv = __ldg(&wp[w_pair]);
            smem_w[rw_lo][c_bf + 0u] = __uint_as_float(wv << 16);
            smem_w[rw_lo][c_bf + 1u] = __uint_as_float(wv & 0xffff0000u);
        }
        unsigned int r1_ld = r0_ld + 16u;
        if (r1_ld < rows) {
            const unsigned int* wp = reinterpret_cast<const unsigned int*>(
                weight + (size_t)r1_ld * cols + (size_t)b * 32u
            );
            unsigned int wv = __ldg(&wp[w_pair]);
            smem_w[rw_lo + 16u][c_bf + 0u] = __uint_as_float(wv << 16);
            smem_w[rw_lo + 16u][c_bf + 1u] = __uint_as_float(wv & 0xffff0000u);
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float xv = smem_x[tx][k];
            acc0 = fmaf(smem_w[ty][k], xv, acc0);
            acc1 = fmaf(smem_w[ty + 16u][k], xv, acc1);
        }
        __syncthreads();
    }

    unsigned int t_out = tok_base + tx;
    if (t_out < batch) {
        unsigned int r0 = row_base + ty;
        unsigned int r1 = r0 + 16u;
        if (r0 < rows) {
            size_t idx = (size_t)t_out * rows + r0;
            if (accumulate) out[idx] += acc0;
            else out[idx] = acc0;
        }
        if (r1 < rows) {
            size_t idx = (size_t)t_out * rows + r1;
            if (accumulate) out[idx] += acc1;
            else out[idx] = acc1;
        }
    }
}

// Blackwell BF16 Tensor Core (`nvcuda::wmma` 16x16x16) fused 2D FP8 `w1` (gate) + `w3` (up) + clamped SwiGLU.
// Covers 32 rows x 16 tokens per CTA using 2 warps (64 threads), tiled along `batch` via `blockIdx.y`.
// Grid: `((rows + 31) / 32, (batch + 15) / 16, 1)`, Block: `(64, 1, 1)`.
extern "C" __global__ void ds_fp8_gate_up_silu_batch(
    const unsigned char* w1_vals,
    const unsigned char* w1_scales,
    const unsigned char* w3_vals,
    const unsigned char* w3_scales,
    const float* x_q,
    float* out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    float limit
) {
    using namespace nvcuda;
    __shared__ __align__(32) __nv_bfloat16 smem_w1[32][40];
    __shared__ __align__(32) __nv_bfloat16 smem_w3[32][40];
    __shared__ __align__(32) __nv_bfloat16 smem_x[16][40];
    __shared__ __align__(32) float smem_g[2][256];
    __shared__ __align__(32) float smem_u[2][256];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int row_block = blockIdx.x;
    unsigned int row_base = row_block * 32u;
    unsigned int tok_base = blockIdx.y * 16u;
    unsigned int col_blocks = cols >> 5;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g, acc_u;
    wmma::fill_fragment(acc_g, 0.0f);
    wmma::fill_fragment(acc_u, 0.0f);

    for (unsigned int b = 0; b < col_blocks; ++b) {
        #pragma unroll
        for (unsigned int iter = 0; iter < 2u; ++iter) {
            unsigned int idx = tid + iter * 64u;
            unsigned int tx_ld = idx >> 3;
            unsigned int tx_abs = tok_base + tx_ld;
            unsigned int x_vec = idx & 7u;
            unsigned int c0 = x_vec << 2;
            if (tx_abs < batch) {
                const float4* xp = reinterpret_cast<const float4*>(x_q + (size_t)tx_abs * cols + (size_t)b * 32u);
                float4 v = __ldg(&xp[x_vec]);
                smem_x[tx_ld][c0 + 0u] = __float2bfloat16(v.x);
                smem_x[tx_ld][c0 + 1u] = __float2bfloat16(v.y);
                smem_x[tx_ld][c0 + 2u] = __float2bfloat16(v.z);
                smem_x[tx_ld][c0 + 3u] = __float2bfloat16(v.w);
            } else {
                __nv_bfloat16 z = __float2bfloat16(0.0f);
                smem_x[tx_ld][c0 + 0u] = z;
                smem_x[tx_ld][c0 + 1u] = z;
                smem_x[tx_ld][c0 + 2u] = z;
                smem_x[tx_ld][c0 + 3u] = z;
            }
        }
        float ws1 = ds_e8m0_to_f32(__ldg(&w1_scales[(size_t)row_block * col_blocks + b]));
        float ws3 = ds_e8m0_to_f32(__ldg(&w3_scales[(size_t)row_block * col_blocks + b]));
        #pragma unroll
        for (unsigned int iter = 0; iter < 4u; ++iter) {
            unsigned int idx = tid + iter * 64u;
            unsigned int rw = idx >> 3;
            unsigned int w_word = idx & 7u;
            unsigned int r_abs = row_base + rw;
            unsigned int c0 = w_word << 2;
            if (r_abs < rows) {
                const unsigned int* p1 = reinterpret_cast<const unsigned int*>(
                    w1_vals + (size_t)r_abs * cols + (size_t)b * 32u
                );
                const unsigned int* p3 = reinterpret_cast<const unsigned int*>(
                    w3_vals + (size_t)r_abs * cols + (size_t)b * 32u
                );
                float2 a0, a1, b0, b1;
                ds_decode_e4m3x4(__ldg(&p1[w_word]), a0, a1);
                ds_decode_e4m3x4(__ldg(&p3[w_word]), b0, b1);
                smem_w1[rw][c0 + 0u] = __float2bfloat16(a0.x * ws1);
                smem_w1[rw][c0 + 1u] = __float2bfloat16(a0.y * ws1);
                smem_w1[rw][c0 + 2u] = __float2bfloat16(a1.x * ws1);
                smem_w1[rw][c0 + 3u] = __float2bfloat16(a1.y * ws1);
                smem_w3[rw][c0 + 0u] = __float2bfloat16(b0.x * ws3);
                smem_w3[rw][c0 + 1u] = __float2bfloat16(b0.y * ws3);
                smem_w3[rw][c0 + 2u] = __float2bfloat16(b1.x * ws3);
                smem_w3[rw][c0 + 3u] = __float2bfloat16(b1.y * ws3);
            } else {
                __nv_bfloat16 z = __float2bfloat16(0.0f);
                smem_w1[rw][c0 + 0u] = z;
                smem_w1[rw][c0 + 1u] = z;
                smem_w1[rw][c0 + 2u] = z;
                smem_w1[rw][c0 + 3u] = z;
                smem_w3[rw][c0 + 0u] = z;
                smem_w3[rw][c0 + 1u] = z;
                smem_w3[rw][c0 + 2u] = z;
                smem_w3[rw][c0 + 3u] = z;
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0; k < 32u; k += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a1_frag, a3_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
            wmma::load_matrix_sync(b_frag, &smem_x[0][k], 40);
            wmma::load_matrix_sync(a1_frag, &smem_w1[warp * 16u][k], 40);
            wmma::load_matrix_sync(a3_frag, &smem_w3[warp * 16u][k], 40);
            wmma::mma_sync(acc_g, a1_frag, b_frag, acc_g);
            wmma::mma_sync(acc_u, a3_frag, b_frag, acc_u);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(smem_g[warp], acc_g, 16, wmma::mem_col_major);
    wmma::store_matrix_sync(smem_u[warp], acc_u, 16, wmma::mem_col_major);
    __syncwarp();
    #pragma unroll
    for (unsigned int i = 0; i < 8u; ++i) {
        unsigned int at = lane + i * 32u;
        unsigned int tok = tok_base + (at >> 4);
        unsigned int r_off = at & 15u;
        unsigned int r_abs = row_base + warp * 16u + r_off;
        if (tok < batch && r_abs < rows) {
            float gc = fminf(smem_g[warp][at], limit);
            float uc = fmaxf(-limit, fminf(smem_u[warp][at], limit));
            out[(size_t)tok * rows + r_abs] = (gc / (1.0f + expf(-gc))) * uc;
        }
    }
}

// Blackwell BF16 Tensor Core (`nvcuda::wmma` 16x16x16) 2D FP8 block-diagonal `wo_a` (`batch <= 16`).
// Matches exact BF16-rounded `wo_a` weights and lossless FP8 E4M3*UE8M0 `attn_o_q` activations!
// Uses K=64 tiles with 128-bit `uint4` weight loads across 32 rows (one `row_block` within a single
// `o_group`) x 16 tokens using 2 warps (64 threads).
// Grid: `((o_groups * o_lora_rank + 31) / 32, 1, 1)`, Block: `(64, 1, 1)`.
extern "C" __global__ void ds_grouped_wo_a_fp8_batch(
    const float* attn_o_q,
    const unsigned char* wo_a_vals,
    const unsigned char* wo_a_scales,
    float* wo_mid,
    unsigned int o_groups,
    unsigned int group_in,
    unsigned int o_lora_rank,
    unsigned int batch
) {
    using namespace nvcuda;
    __shared__ __align__(32) __nv_bfloat16 smem_w[32][72];
    __shared__ __align__(32) __nv_bfloat16 smem_x[16][72];
    __shared__ __align__(32) float smem_c[2][256];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int row_block = blockIdx.x;
    unsigned int row_base = row_block * 32u;
    unsigned int total_rows = o_groups * o_lora_rank;
    if (row_base >= total_rows) return;
    unsigned int g = row_base / o_lora_rank;
    unsigned int col_blocks = group_in >> 5;
    unsigned int tok_in_stride = o_groups * group_in;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (unsigned int b = 0; b < col_blocks; b += 2u) {
        #pragma unroll
        for (unsigned int iter = 0; iter < 4u; ++iter) {
            unsigned int idx = tid + iter * 64u; // 0..255
            unsigned int tx_ld = idx >> 4;       // 0..15
            unsigned int x_vec = idx & 15u;      // 0..15 (float4 -> 64 cols)
            unsigned int c0 = x_vec << 2;
            if (tx_ld < batch && (b + (x_vec >> 3)) < col_blocks) {
                const float4* xp = reinterpret_cast<const float4*>(
                    attn_o_q + (size_t)tx_ld * tok_in_stride + (size_t)g * group_in + (size_t)b * 32u
                );
                float4 v = __ldg(&xp[x_vec]);
                smem_x[tx_ld][c0 + 0u] = __float2bfloat16(v.x);
                smem_x[tx_ld][c0 + 1u] = __float2bfloat16(v.y);
                smem_x[tx_ld][c0 + 2u] = __float2bfloat16(v.z);
                smem_x[tx_ld][c0 + 3u] = __float2bfloat16(v.w);
            } else {
                __nv_bfloat16 z = __float2bfloat16(0.0f);
                smem_x[tx_ld][c0 + 0u] = z;
                smem_x[tx_ld][c0 + 1u] = z;
                smem_x[tx_ld][c0 + 2u] = z;
                smem_x[tx_ld][c0 + 3u] = z;
            }
        }
        float ws0 = ds_e8m0_to_f32(__ldg(&wo_a_scales[(size_t)row_block * col_blocks + b]));
        float ws1 = (b + 1u < col_blocks)
            ? ds_e8m0_to_f32(__ldg(&wo_a_scales[(size_t)row_block * col_blocks + b + 1u]))
            : 0.0f;
        #pragma unroll
        for (unsigned int iter = 0; iter < 2u; ++iter) {
            unsigned int idx = tid + iter * 64u; // 0..127 (32 rows * 4 uint4 words)
            unsigned int rw = idx >> 2;          // 0..31
            unsigned int q = idx & 3u;           // 0..3 (16 FP8 each -> 64 cols)
            unsigned int r_abs = row_base + rw;
            unsigned int b_sub = b + (q >> 1);
            unsigned int c0 = q << 4;
            if (r_abs < total_rows && b_sub < col_blocks) {
                float ws = (q < 2u) ? ws0 : ws1;
                const uint4* wp = reinterpret_cast<const uint4*>(
                    wo_a_vals + (size_t)r_abs * group_in + (size_t)b * 32u
                );
                uint4 v = __ldg(&wp[q]);
                unsigned int words[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (unsigned int wi = 0u; wi < 4u; ++wi) {
                    float2 p0, p1;
                    ds_decode_e4m3x4(words[wi], p0, p1);
                    smem_w[rw][c0 + wi * 4u + 0u] = __float2bfloat16(p0.x * ws);
                    smem_w[rw][c0 + wi * 4u + 1u] = __float2bfloat16(p0.y * ws);
                    smem_w[rw][c0 + wi * 4u + 2u] = __float2bfloat16(p1.x * ws);
                    smem_w[rw][c0 + wi * 4u + 3u] = __float2bfloat16(p1.y * ws);
                }
            } else {
                __nv_bfloat16 z = __float2bfloat16(0.0f);
                #pragma unroll
                for (unsigned int j = 0u; j < 16u; ++j) smem_w[rw][c0 + j] = z;
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0; k < 64u; k += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &smem_w[warp * 16u][k], 72);
            wmma::load_matrix_sync(b_frag, &smem_x[0][k], 72);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(smem_c[warp], acc, 16, wmma::mem_col_major);
    __syncwarp();
    #pragma unroll
    for (unsigned int i = 0; i < 8u; ++i) {
        unsigned int at = lane + i * 32u;
        unsigned int tok = at >> 4;
        unsigned int r_off = at & 15u;
        unsigned int r_abs = row_base + warp * 16u + r_off;
        if (tok < batch && r_abs < total_rows) {
            wo_mid[(size_t)tok * total_rows + r_abs] = smem_c[warp][at];
        }
    }
}

// Shared-memory 32x16 tiled BF16 block-diagonal `wo_a` (multi-tile `blockIdx.y`, `o_lora_rank % 32 == 0`).
// Grid: `((o_groups * o_lora_rank + 31) / 32, (batch + 15) / 16, 1)`, Block: `(16, 16, 1)`.
extern "C" __global__ void ds_grouped_wo_a_bf16_batch(
    const float* attn_o_q,
    const unsigned short* wo_a_bf16,
    float* wo_mid,
    unsigned int o_groups,
    unsigned int group_in,
    unsigned int o_lora_rank,
    unsigned int batch
) {
    __shared__ float smem_w[32][33];
    __shared__ float smem_x[16][33];

    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;
    unsigned int tid = ty * 16u + tx;
    unsigned int row_base = blockIdx.x * 32u;
    unsigned int tok_base = blockIdx.y * 16u;
    unsigned int total_rows = o_groups * o_lora_rank;
    if (row_base >= total_rows) return;
    unsigned int g = row_base / o_lora_rank;
    unsigned int col_blocks = group_in >> 5;
    unsigned int tok_in_stride = o_groups * group_in;

    unsigned int tx_ld = tid >> 3;
    unsigned int x_vec = tid & 7u;
    unsigned int rw_lo = tid >> 4;
    unsigned int w_pair = tid & 15u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (unsigned int b = 0; b < col_blocks; ++b) {
        if (tid < 128u) {
            unsigned int c0 = x_vec << 2;
            unsigned int tx_abs = tok_base + tx_ld;
            if (tx_abs < batch) {
                const float4* xp = reinterpret_cast<const float4*>(
                    attn_o_q + (size_t)tx_abs * tok_in_stride + (size_t)g * group_in + (size_t)b * 32u
                );
                float4 v = __ldg(&xp[x_vec]);
                smem_x[tx_ld][c0 + 0u] = v.x;
                smem_x[tx_ld][c0 + 1u] = v.y;
                smem_x[tx_ld][c0 + 2u] = v.z;
                smem_x[tx_ld][c0 + 3u] = v.w;
            } else {
                smem_x[tx_ld][c0 + 0u] = 0.0f;
                smem_x[tx_ld][c0 + 1u] = 0.0f;
                smem_x[tx_ld][c0 + 2u] = 0.0f;
                smem_x[tx_ld][c0 + 3u] = 0.0f;
            }
        }
        unsigned int c_bf = w_pair << 1;
        unsigned int r0_ld = row_base + rw_lo;
        if (r0_ld < total_rows) {
            const unsigned int* wp = reinterpret_cast<const unsigned int*>(
                wo_a_bf16 + (size_t)r0_ld * group_in + (size_t)b * 32u
            );
            unsigned int wv = __ldg(&wp[w_pair]);
            smem_w[rw_lo][c_bf + 0u] = __uint_as_float(wv << 16);
            smem_w[rw_lo][c_bf + 1u] = __uint_as_float(wv & 0xffff0000u);
        }
        unsigned int r1_ld = r0_ld + 16u;
        if (r1_ld < total_rows) {
            const unsigned int* wp = reinterpret_cast<const unsigned int*>(
                wo_a_bf16 + (size_t)r1_ld * group_in + (size_t)b * 32u
            );
            unsigned int wv = __ldg(&wp[w_pair]);
            smem_w[rw_lo + 16u][c_bf + 0u] = __uint_as_float(wv << 16);
            smem_w[rw_lo + 16u][c_bf + 1u] = __uint_as_float(wv & 0xffff0000u);
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float xv = smem_x[tx][k];
            acc0 = fmaf(smem_w[ty][k], xv, acc0);
            acc1 = fmaf(smem_w[ty + 16u][k], xv, acc1);
        }
        __syncthreads();
    }

    unsigned int t_out = tok_base + tx;
    if (t_out < batch) {
        unsigned int r0 = row_base + ty;
        unsigned int r1 = r0 + 16u;
        if (r0 < total_rows) wo_mid[(size_t)t_out * total_rows + r0] = acc0;
        if (r1 < total_rows) wo_mid[(size_t)t_out * total_rows + r1] = acc1;
    }
}

// ---------------------------------------------------------------------------
// DSpark MTP helpers: target-layer stream mean, bidirectional index builder,
// BF16 Markov embedding lookup, and single-CTA argmax for row-sharded logits.
// ---------------------------------------------------------------------------

// Averages `hc_mult` residual streams for each token `t in 0..batch` into
// `dst[t * stride_out + slot_offset .. + h]`.
// Grid: (ceil(h / 256), batch, 1), Block: (256, 1, 1).
extern "C" __global__ void ds_mean_streams(
    const float* __restrict__ streams,
    float* __restrict__ dst,
    unsigned int hc_mult,
    unsigned int h,
    unsigned int stride_out,
    unsigned int slot_offset
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (j >= h) return;
    const float* s = streams + (size_t)t * hc_mult * h;
    float acc = 0.0f;
    for (unsigned int c = 0; c < hc_mult; ++c) {
        acc += s[(size_t)c * h + j];
    }
    dst[(size_t)t * stride_out + slot_offset + j] = acc * (1.0f / (float)hc_mult);
}

// Fills DSpark bidirectional attention slot indices:
// `[0, 1, ..., valid_win - 1, win_size, win_size + 1, ..., win_size + block_size - 1]`.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void ds_dspark_fill_idxs(
    int* __restrict__ out,
    unsigned int valid_win,
    unsigned int win_size,
    unsigned int block_size
) {
    unsigned int total = valid_win + block_size;
    for (unsigned int i = threadIdx.x; i < total; i += blockDim.x) {
        out[i] = (i < valid_win) ? (int)i : (int)(win_size + (i - valid_win));
    }
}

// Decodes one BF16 row `table[token_id, 0..dim]` into f32 `out[0..dim]`.
// Grid: (ceil(dim / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void ds_bf16_embed_row(
    const unsigned short* __restrict__ table,
    float* __restrict__ out,
    unsigned int token_id,
    unsigned int dim
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim) return;
    unsigned short bits = table[(size_t)token_id * dim + j];
    out[j] = __uint_as_float((unsigned int)bits << 16);
}

// Single-CTA argmax over `logits[0..n]`, writing `(best_val, (float)(vocab_start + best_idx))`
// into `out_pair[0..2]`. Ties break toward the larger index to match Rust `Iterator::max_by`.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void ds_argmax_f32(
    const float* __restrict__ logits,
    float* __restrict__ out_pair,
    unsigned int n,
    unsigned int vocab_start
) {
    __shared__ float smem_val[8];
    __shared__ unsigned int smem_idx[8];

    unsigned int tid = threadIdx.x;
    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0u;
    int has_any = 0;

    for (unsigned int i = tid; i < n; i += blockDim.x) {
        float v = __ldg(&logits[i]);
        if (!has_any || v > best_v || (v == best_v && i > best_i)) {
            best_v = v;
            best_i = i;
            has_any = 1;
        }
    }

    // Warp reduction.
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        int ohas = __shfl_xor_sync(0xffffffffu, has_any, off);
        if (ohas && (!has_any || ov > best_v || (ov == best_v && oi > best_i))) {
            best_v = ov;
            best_i = oi;
            has_any = 1;
        }
    }

    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    if (lane == 0u) {
        smem_val[warp] = has_any ? best_v : -3.402823466e+38f;
        smem_idx[warp] = has_any ? best_i : 0u;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv = smem_val[0];
        unsigned int fi = smem_idx[0];
        for (unsigned int w = 1u; w < 8u; ++w) {
            float wv = smem_val[w];
            unsigned int wi = smem_idx[w];
            if (wv > fv || (wv == fv && wi > fi)) {
                fv = wv;
                fi = wi;
            }
        }
        out_pair[0] = fv;
        out_pair[1] = (float)(vocab_start + fi);
    }
}

// Batched single-CTA-per-token argmax over `logits[tok, 0..n]`, writing
// `(best_val, (float)(vocab_start + best_idx))` into `out_pairs[tok * 2 .. +2]`.
// Ties break toward the LOWER index to match `Sampler::pick`.
// Grid: `(batch, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_argmax_f32_batch_low_tie(
    const float* __restrict__ logits,
    float* __restrict__ out_pairs,
    unsigned int n,
    unsigned int vocab_start
) {
    __shared__ float smem_val[8];
    __shared__ unsigned int smem_idx[8];

    unsigned int tok = blockIdx.x;
    unsigned int tid = threadIdx.x;
    const float* row = logits + (size_t)tok * n;
    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0u;
    int has_any = 0;

    for (unsigned int i = tid; i < n; i += blockDim.x) {
        float v = __ldg(&row[i]);
        if (!has_any || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
            has_any = 1;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        int ohas = __shfl_xor_sync(0xffffffffu, has_any, off);
        if (ohas && (!has_any || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
            has_any = 1;
        }
    }

    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    if (lane == 0u) {
        smem_val[warp] = has_any ? best_v : -3.402823466e+38f;
        smem_idx[warp] = has_any ? best_i : 0u;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv = smem_val[0];
        unsigned int fi = smem_idx[0];
        for (unsigned int w = 1u; w < 8u; ++w) {
            float wv = smem_val[w];
            unsigned int wi = smem_idx[w];
            if (wv > fv || (wv == fv && wi < fi)) {
                fv = wv;
                fi = wi;
            }
        }
        out_pairs[(size_t)tok * 2u] = fv;
        out_pairs[(size_t)tok * 2u + 1u] = (float)(vocab_start + fi);
    }
}

// Single-CTA top-2 argmax over `logits[0..n]`, writing
// `(best_val, (float)(vocab_start + best_idx), second_val)` into `out_triple[0..3]`.
// Ties break toward the larger index to match `ds_argmax_f32` / Rust `Iterator::max_by`.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void ds_argmax_f32_top2(
    const float* __restrict__ logits,
    float* __restrict__ out_triple,
    unsigned int n,
    unsigned int vocab_start
) {
    __shared__ float smem_val[8];
    __shared__ unsigned int smem_idx[8];
    __shared__ float smem_sec[8];
    __shared__ int smem_has[8];

    unsigned int tid = threadIdx.x;
    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0u;
    float sec_v = -3.402823466e+38f;
    int has_any = 0;

    for (unsigned int i = tid; i < n; i += blockDim.x) {
        float v = __ldg(&logits[i]);
        if (!has_any || v > best_v || (v == best_v && i > best_i)) {
            if (has_any) sec_v = fmaxf(sec_v, best_v);
            best_v = v;
            best_i = i;
            has_any = 1;
        } else if (v > sec_v) {
            sec_v = v;
        }
    }

    // Disjoint-index warp butterfly reduction preserving exact top-2 values.
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        float os = __shfl_xor_sync(0xffffffffu, sec_v, off);
        int ohas = __shfl_xor_sync(0xffffffffu, has_any, off);
        if (ohas) {
            if (!has_any) {
                best_v = ov;
                best_i = oi;
                sec_v = os;
                has_any = 1;
            } else if (ov > best_v || (ov == best_v && oi > best_i)) {
                sec_v = fmaxf(os, best_v);
                best_v = ov;
                best_i = oi;
            } else if (oi != best_i) {
                sec_v = fmaxf(sec_v, ov);
            }
        }
    }

    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    if (lane == 0u) {
        smem_val[warp] = best_v;
        smem_idx[warp] = best_i;
        smem_sec[warp] = sec_v;
        smem_has[warp] = has_any;
    }
    __syncthreads();

    if (tid == 0u) {
        float fv = -3.402823466e+38f;
        unsigned int fi = 0u;
        float fs = -3.402823466e+38f;
        int fhas = 0;
        for (unsigned int w = 0u; w < 8u; ++w) {
            if (!smem_has[w]) continue;
            float wv = smem_val[w];
            unsigned int wi = smem_idx[w];
            float ws = smem_sec[w];
            if (!fhas) {
                fv = wv;
                fi = wi;
                fs = ws;
                fhas = 1;
            } else if (wv > fv || (wv == fv && wi > fi)) {
                fs = fmaxf(ws, fv);
                fv = wv;
                fi = wi;
            } else {
                fs = fmaxf(fs, wv);
            }
        }
        out_triple[0] = fv;
        out_triple[1] = (float)(vocab_start + fi);
        out_triple[2] = fs;
    }
}

// Extracts every `(vocab_start + i, logit)` pair with `logit >= best_v_arr[b] - delta - 1e-3f`
// into `out_pairs[b, 0..cap)` (`uint2`: `.x = global_token_id`, `.y = __float_as_uint(logit)`).
// If `!isfinite(best_v_arr[b])` or the count exceeds `cap`, `out_counts[b] > cap` signals
// overflow so the host can download that row directly.
// Grid: `(64, batch, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_filter_near_logits(
    const float* __restrict__ logits,
    const float* __restrict__ best_v_arr,
    uint2* __restrict__ out_pairs,
    unsigned int* __restrict__ out_counts,
    unsigned int batch,
    unsigned int vocab_count,
    unsigned int vocab_start,
    float delta,
    unsigned int cap
) {
    unsigned int b = blockIdx.y;
    if (b >= batch) return;
    float best_v = best_v_arr[b];
    if (!isfinite(best_v)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) out_counts[b] = cap + 1u;
        return;
    }
    float floor_v = best_v - delta - 1e-3f;
    const float* row = logits + (size_t)b * vocab_count;
    uint2* dst = out_pairs + (size_t)b * cap;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int stride = gridDim.x * blockDim.x;
    unsigned int start = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int n_iters = (vocab_count + stride - 1u) / stride;

    for (unsigned int it = 0u; it < n_iters; ++it) {
        unsigned int i = start + it * stride;
        bool in_bounds = i < vocab_count;
        float v = in_bounds ? __ldg(&row[i]) : -INFINITY;
        bool keep = in_bounds && (v >= floor_v);
        unsigned int mask = __ballot_sync(0xffffffffu, keep);
        if (mask != 0u) {
            unsigned int cnt = __popc(mask);
            unsigned int base = 0u;
            if (lane == 0u) base = atomicAdd(&out_counts[b], cnt);
            base = __shfl_sync(0xffffffffu, base, 0);
            if (keep) {
                unsigned int rank = __popc(mask & ((1u << lane) - 1u));
                unsigned int pos = base + rank;
                if (pos < cap) {
                    dst[pos] = make_uint2(vocab_start + i, __float_as_uint(v));
                }
            }
        }
    }
}

// Batched single-CTA-per-token softmax stats over `logits[tok, 0..n]`.
// Writes `[local_max, local_sum_exp, draft_logit]` into `out_stats[tok * 3 .. +3]`, where
// `draft_logit` is `logits[tok, draft_ids[tok] - vocab_start]` when `draft_ids != nullptr`
// and this rank owns `draft_ids[tok]`, else `0.0f`.
// Grid: `(batch, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_softmax_stats_batch(
    const float* __restrict__ logits,
    const unsigned int* __restrict__ draft_ids,
    float* __restrict__ out_stats,
    unsigned int n,
    unsigned int vocab_start,
    float inv_temp
) {
    __shared__ float smem_max[8];
    __shared__ double smem_sum[8];
    __shared__ float b_max;

    unsigned int tok = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    const float* row = logits + (size_t)tok * n;

    float best_v = -3.402823466e+38f;
    int has_any = 0;
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        float v = __ldg(&row[i]);
        if (!has_any || v > best_v) {
            best_v = v;
            has_any = 1;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int ohas = __shfl_xor_sync(0xffffffffu, has_any, off);
        if (ohas && (!has_any || ov > best_v)) {
            best_v = ov;
            has_any = 1;
        }
    }
    if (lane == 0u) {
        smem_max[warp] = has_any ? best_v : -3.402823466e+38f;
    }
    __syncthreads();
    if (tid == 0u) {
        float fv = smem_max[0];
        for (unsigned int w = 1u; w < 8u; ++w) {
            if (smem_max[w] > fv) fv = smem_max[w];
        }
        b_max = fv;
    }
    __syncthreads();

    double dm = (double)b_max;
    double inv_t = (double)inv_temp;
    double acc = 0.0;
    if (n > 0u) {
        for (unsigned int i = tid; i < n; i += blockDim.x) {
            double v = (double)__ldg(&row[i]);
            acc += exp((v - dm) * inv_t);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0u) {
        smem_sum[warp] = acc;
    }
    __syncthreads();

    if (tid == 0u) {
        double tot = 0.0;
        for (unsigned int w = 0u; w < 8u; ++w) {
            tot += smem_sum[w];
        }
        float dlogit = 0.0f;
        if (draft_ids != nullptr && n > 0u) {
            unsigned int did = draft_ids[tok];
            if (did >= vocab_start && did < vocab_start + n) {
                dlogit = row[did - vocab_start];
            }
        }
        out_stats[(size_t)tok * 3u] = b_max;
        out_stats[(size_t)tok * 3u + 1u] = (float)tot;
        out_stats[(size_t)tok * 3u + 2u] = dlogit;
    }
}

// Single-CTA deterministic CDF pick over `logits[0..n]` on the winning vocab shard.
// Writes `[chosen_logit, (float)(vocab_start + chosen_idx)]` into `out_pair[0..2]`.
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_softmax_pick_rank(
    const float* __restrict__ logits,
    float* __restrict__ out_pair,
    unsigned int n,
    unsigned int vocab_start,
    float local_max,
    float inv_temp,
    double target_mass
) {
    __shared__ double smem_w[256];
    __shared__ double smem_warp[8];
    __shared__ int found;
    __shared__ unsigned int chosen_i;
    __shared__ unsigned int last_pos;
    __shared__ double running;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    if (tid == 0u) {
        found = 0;
        chosen_i = (n > 0u) ? (n - 1u) : 0u;
        last_pos = chosen_i;
        running = 0.0;
    }
    __syncthreads();

    double dm = (double)local_max;
    double inv_t = (double)inv_temp;
    for (unsigned int base = 0u; base < n; base += 256u) {
        if (found) break;
        unsigned int idx = base + tid;
        double w = (idx < n) ? exp(((double)__ldg(&logits[idx]) - dm) * inv_t) : 0.0;
        smem_w[tid] = w;
        double val = w;
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_xor_sync(0xffffffffu, val, off);
        }
        if (lane == 0u) {
            smem_warp[warp] = val;
        }
        __syncthreads();
        if (tid == 0u) {
            double chunk_tot = 0.0;
            for (unsigned int wi = 0u; wi < 8u; ++wi) chunk_tot += smem_warp[wi];
            unsigned int lim = (n - base < 256u) ? (n - base) : 256u;
            if (running + chunk_tot > target_mass) {
                double cum = running;
                for (unsigned int k = 0u; k < lim; ++k) {
                    double wk = smem_w[k];
                    if (wk > 0.0) last_pos = base + k;
                    cum += wk;
                    if (cum > target_mass) {
                        chosen_i = base + k;
                        found = 1;
                        break;
                    }
                }
                running = cum;
            } else {
                if (chunk_tot > 0.0) last_pos = base + lim - 1u;
                running += chunk_tot;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        unsigned int fi = found ? chosen_i : last_pos;
        out_pair[0] = (n > 0u) ? logits[fi] : 0.0f;
        out_pair[1] = (float)(vocab_start + fi);
    }
}

// Single-CTA residual mass `sum_{i=0..n} max(0, p(i) - q(i))` for one vocab shard.
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_residual_mass(
    const float* __restrict__ p_logits,
    const float* __restrict__ q_logits,
    float* __restrict__ out_mass,
    unsigned int n,
    float p_max,
    double p_inv_z,
    float q_max,
    double q_inv_z,
    float inv_temp
) {
    __shared__ double smem_sum[8];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    double pm = (double)p_max;
    double qm = (double)q_max;
    double inv_t = (double)inv_temp;

    double acc = 0.0;
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        double p = exp(((double)__ldg(&p_logits[i]) - pm) * inv_t) * p_inv_z;
        double q = exp(((double)__ldg(&q_logits[i]) - qm) * inv_t) * q_inv_z;
        double diff = p - q;
        if (diff > 0.0) acc += diff;
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0u) {
        smem_sum[warp] = acc;
    }
    __syncthreads();
    if (tid == 0u) {
        double tot = 0.0;
        for (unsigned int w = 0u; w < 8u; ++w) tot += smem_sum[w];
        out_mass[0] = (float)tot;
    }
}

// Single-CTA deterministic CDF pick over `max(0, p(i) - q(i))` on the winning vocab shard.
// Writes `(float)(vocab_start + chosen_idx)` into `out_id[0]`.
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_residual_pick(
    const float* __restrict__ p_logits,
    const float* __restrict__ q_logits,
    float* __restrict__ out_id,
    unsigned int n,
    unsigned int vocab_start,
    float p_max,
    double p_inv_z,
    float q_max,
    double q_inv_z,
    float inv_temp,
    double target_mass
) {
    __shared__ double smem_w[256];
    __shared__ double smem_warp[8];
    __shared__ int found;
    __shared__ unsigned int chosen_i;
    __shared__ unsigned int last_pos;
    __shared__ double running;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    if (tid == 0u) {
        found = 0;
        chosen_i = (n > 0u) ? (n - 1u) : 0u;
        last_pos = chosen_i;
        running = 0.0;
    }
    __syncthreads();

    double pm = (double)p_max;
    double qm = (double)q_max;
    double inv_t = (double)inv_temp;
    for (unsigned int base = 0u; base < n; base += 256u) {
        if (found) break;
        unsigned int idx = base + tid;
        double w = 0.0;
        if (idx < n) {
            double p = exp(((double)__ldg(&p_logits[idx]) - pm) * inv_t) * p_inv_z;
            double q = exp(((double)__ldg(&q_logits[idx]) - qm) * inv_t) * q_inv_z;
            double diff = p - q;
            if (diff > 0.0) w = diff;
        }
        smem_w[tid] = w;
        double val = w;
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_xor_sync(0xffffffffu, val, off);
        }
        if (lane == 0u) {
            smem_warp[warp] = val;
        }
        __syncthreads();
        if (tid == 0u) {
            double chunk_tot = 0.0;
            for (unsigned int wi = 0u; wi < 8u; ++wi) chunk_tot += smem_warp[wi];
            unsigned int lim = (n - base < 256u) ? (n - base) : 256u;
            if (running + chunk_tot > target_mass) {
                double cum = running;
                for (unsigned int k = 0u; k < lim; ++k) {
                    double wk = smem_w[k];
                    if (wk > 0.0) last_pos = base + k;
                    cum += wk;
                    if (cum > target_mass) {
                        chosen_i = base + k;
                        found = 1;
                        break;
                    }
                }
                running = cum;
            } else {
                if (chunk_tot > 0.0) {
                    for (unsigned int k = lim; k > 0u; --k) {
                        if (smem_w[k - 1u] > 0.0) {
                            last_pos = base + k - 1u;
                            break;
                        }
                    }
                }
                running += chunk_tot;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        unsigned int fi = found ? chosen_i : last_pos;
        out_id[0] = (float)(vocab_start + fi);
    }
}

// Deterministic Gumbel(0, 1) draw `-ln(-ln(u))` from `(seed, token_id)` using exact 23-bit
// open-interval uniform `u in [2^-24, 1 - 2^-24]` in `f32` (always finite, matches CPU bit-for-bit).
__device__ __forceinline__ float ds_gumbel_noise_f32(unsigned long long seed, unsigned int token_id) {
    unsigned long long z =
        (seed ^ ((unsigned long long)token_id * 0x9E3779B97F4A7C15ULL)) + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    float u = ((float)(z >> 41) + 0.5f) * (1.0f / 8388608.0f);
    return -logf(-logf(u));
}

// Single-round distributed Gumbel-Max softmax sampler + exact softmax stats over a vocab shard.
// Writes 6 floats per token `b = blockIdx.x` to `out_stats[b * 6 .. b * 6 + 6]`:
//   [0] local_max, [1] local_sum_exp, [2] local_gumbel_max, [3] (float)best_global_tok,
//   [4] best_tok_logit, [5] local_draft_logit (0 if `draft_ids == nullptr` or not on this shard).
// Grid: `(batch, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_gumbel_softmax_batch(
    const float* __restrict__ logits,
    const unsigned int* __restrict__ draft_ids,
    float* __restrict__ out_stats,
    unsigned int n,
    unsigned int vocab_start,
    float inv_temp,
    unsigned long long seed_base,
    unsigned long long seed_stride
) {
    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];
    __shared__ float sm_gmax[8];
    __shared__ unsigned int sm_gid[8];
    __shared__ float sm_glgt[8];

    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    const float* row = logits + (size_t)b * n;
    unsigned long long pos_seed = seed_base + (unsigned long long)b * seed_stride;

    float m = -3.402823466e+38f;
    float gm = -3.402823466e+38f;
    unsigned int best_id = vocab_start;
    float best_lgt = 0.0f;
    bool has_g = false;

    for (unsigned int i = tid; i < n; i += 256u) {
        float v = __ldg(&row[i]);
        if (!isnan(v)) {
            if (v > m) m = v;
            unsigned int gid = vocab_start + i;
            float s = v * inv_temp + ds_gumbel_noise_f32(pos_seed, gid);
            if (!has_g || s > gm || (s == gm && gid < best_id)) {
                gm = s;
                best_id = gid;
                best_lgt = v;
                has_g = true;
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, m, off);
        if (om > m) m = om;
        float ogm = __shfl_xor_sync(0xffffffffu, gm, off);
        unsigned int oid = __shfl_xor_sync(0xffffffffu, best_id, off);
        float olgt = __shfl_xor_sync(0xffffffffu, best_lgt, off);
        int oh = __shfl_xor_sync(0xffffffffu, has_g ? 1 : 0, off);
        if (oh && (!has_g || ogm > gm || (ogm == gm && oid < best_id))) {
            gm = ogm;
            best_id = oid;
            best_lgt = olgt;
            has_g = true;
        }
    }
    if (lane == 0u) {
        sm_max[warp] = m;
        sm_gmax[warp] = has_g ? gm : -3.402823466e+38f;
        sm_gid[warp] = best_id;
        sm_glgt[warp] = best_lgt;
    }
    __syncthreads();
    if (tid == 0u) {
        float bm = sm_max[0];
        float bgm = sm_gmax[0];
        unsigned int bgid = sm_gid[0];
        float bglgt = sm_glgt[0];
        for (unsigned int w = 1u; w < 8u; ++w) {
            if (sm_max[w] > bm) bm = sm_max[w];
            if (sm_gmax[w] > bgm || (sm_gmax[w] == bgm && sm_gid[w] < bgid)) {
                bgm = sm_gmax[w];
                bgid = sm_gid[w];
                bglgt = sm_glgt[w];
            }
        }
        sm_max[0] = bm;
        sm_gmax[0] = bgm;
        sm_gid[0] = bgid;
        sm_glgt[0] = bglgt;
    }
    __syncthreads();
    float local_max = sm_max[0];

    float s_exp = 0.0f;
    for (unsigned int i = tid; i < n; i += 256u) {
        float v = __ldg(&row[i]);
        if (!isnan(v)) {
            s_exp += expf((v - local_max) * inv_temp);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        s_exp += __shfl_xor_sync(0xffffffffu, s_exp, off);
    }
    if (lane == 0u) {
        sm_sum[warp] = s_exp;
    }
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (unsigned int w = 0u; w < 8u; ++w) tot += sm_sum[w];
        float dlogit = 0.0f;
        if (draft_ids != nullptr) {
            unsigned int d = draft_ids[b];
            if (d >= vocab_start && d < vocab_start + n) {
                dlogit = __ldg(&row[d - vocab_start]);
            }
        }
        float* dst = out_stats + (size_t)b * 6u;
        dst[0] = local_max;
        dst[1] = tot;
        dst[2] = sm_gmax[0];
        dst[3] = (float)sm_gid[0];
        dst[4] = sm_glgt[0];
        dst[5] = dlogit;
    }
}

// Single-round distributed Gumbel-Max sampler over the exact speculative residual `max(0, p(i) - q(i))`.
// Writes `[best_score, (float)best_global_tok]` to `out_pair` (`best_score = -1e38f` if no `p > q` on this shard).
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_gumbel_residual_sample(
    const float* __restrict__ p_logits,
    const float* __restrict__ q_logits,
    float* __restrict__ out_pair,
    unsigned int n,
    unsigned int vocab_start,
    float p_max,
    float p_inv_z,
    float q_max,
    float q_inv_z,
    float inv_temp,
    unsigned long long res_seed
) {
    __shared__ float sm_sc[8];
    __shared__ unsigned int sm_id[8];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;

    float best_sc = -1.0e38f;
    unsigned int best_id = vocab_start;
    bool has_any = false;
    for (unsigned int i = tid; i < n; i += 256u) {
        float p = expf((__ldg(&p_logits[i]) - p_max) * inv_temp) * p_inv_z;
        float q = expf((__ldg(&q_logits[i]) - q_max) * inv_temp) * q_inv_z;
        float diff = p - q;
        if (diff > 0.0f) {
            unsigned int gid = vocab_start + i;
            float sc = logf(diff) + ds_gumbel_noise_f32(res_seed, gid);
            if (!has_any || sc > best_sc || (sc == best_sc && gid < best_id)) {
                best_sc = sc;
                best_id = gid;
                has_any = true;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float osc = __shfl_xor_sync(0xffffffffu, best_sc, off);
        unsigned int oid = __shfl_xor_sync(0xffffffffu, best_id, off);
        int oh = __shfl_xor_sync(0xffffffffu, has_any ? 1 : 0, off);
        if (oh && (!has_any || osc > best_sc || (osc == best_sc && oid < best_id))) {
            best_sc = osc;
            best_id = oid;
            has_any = true;
        }
    }
    if (lane == 0u) {
        sm_sc[warp] = has_any ? best_sc : -1.0e38f;
        sm_id[warp] = best_id;
    }
    __syncthreads();
    if (tid == 0u) {
        float bsc = sm_sc[0];
        unsigned int bid = sm_id[0];
        for (unsigned int w = 1u; w < 8u; ++w) {
            if (sm_sc[w] > bsc || (sm_sc[w] == bsc && sm_id[w] < bid)) {
                bsc = sm_sc[w];
                bid = sm_id[w];
            }
        }
        out_pair[0] = bsc;
        out_pair[1] = (float)bid;
    }
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1 Vision (32-layer ViT + 3x3 Aligner) and VL prefill helpers.
// ---------------------------------------------------------------------------

// Replicates precomputed f32 image-span embeddings `[batch, hidden]` across `hc_mult` streams
// and initializes `hc_pre_a` to `identity_pre`.
// Grid: `(ceil(hidden / 256), batch, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_embed_f32_replicate_batch(
    const float* __restrict__ embeds,
    const float* __restrict__ identity_pre,
    float* __restrict__ streams,
    float* __restrict__ hc_pre_a,
    unsigned int hc_mult,
    unsigned int hidden
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tok = blockIdx.y;
    if (j < hc_mult) {
        hc_pre_a[(size_t)tok * hc_mult + j] = identity_pre[j];
    }
    if (j >= hidden) return;
    float v = embeds[(size_t)tok * hidden + j];
    float* dst = streams + (size_t)tok * hc_mult * hidden;
    for (unsigned int s = 0; s < hc_mult; ++s) {
        dst[(size_t)s * hidden + j] = v;
    }
}

// Tiled general BF16 GEMM for ViT / Aligner: `out[t, r] = (add_res ? out[t, r] : 0) + (bias ? bias[r] : 0) + dot(W[r], x[t])`.
// Supports arbitrary `rows`, `cols`, and `n_tokens`.
// Grid: `(ceil(rows / 32), ceil(n_tokens / 16), 1)`, Block: `(16, 16, 1)`.
extern "C" __global__ void ds_vit_bf16_linear(
    const unsigned short* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int n_tokens,
    unsigned int add_residual
) {
    __shared__ float smem_w[32][33];
    __shared__ float smem_x[16][33];

    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;
    unsigned int tid = ty * 16u + tx;
    unsigned int row_base = blockIdx.x * 32u;
    unsigned int tok_base = blockIdx.y * 16u;
    if (row_base >= rows || tok_base >= n_tokens) return;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (unsigned int c_base = 0; c_base < cols; c_base += 32u) {
        // Load up to 16 tokens x 32 cols into smem_x (256 threads load 2 elements each).
        for (unsigned int iter = 0; iter < 2u; ++iter) {
            unsigned int idx = tid + iter * 256u;
            unsigned int t_loc = idx >> 5;
            unsigned int k_loc = idx & 31u;
            unsigned int t_abs = tok_base + t_loc;
            unsigned int c_abs = c_base + k_loc;
            smem_x[t_loc][k_loc] = (t_abs < n_tokens && c_abs < cols) ? __ldg(&x[(size_t)t_abs * cols + c_abs]) : 0.0f;
        }
        // Load up to 32 rows x 32 cols into smem_w (256 threads load 4 elements each).
        for (unsigned int iter = 0; iter < 4u; ++iter) {
            unsigned int idx = tid + iter * 256u;
            unsigned int r_loc = idx >> 5;
            unsigned int k_loc = idx & 31u;
            unsigned int r_abs = row_base + r_loc;
            unsigned int c_abs = c_base + k_loc;
            smem_w[r_loc][k_loc] = (r_abs < rows && c_abs < cols)
                ? ds_bf16_to_f32(__ldg(&weight[(size_t)r_abs * cols + c_abs]))
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0; k < 32u; ++k) {
            float xv = smem_x[tx][k];
            acc0 = fmaf(smem_w[ty][k], xv, acc0);
            acc1 = fmaf(smem_w[ty + 16u][k], xv, acc1);
        }
        __syncthreads();
    }

    unsigned int t_abs = tok_base + tx;
    if (t_abs < n_tokens) {
        unsigned int r0 = row_base + ty;
        if (r0 < rows) {
            float v = acc0 + (bias ? __ldg(&bias[r0]) : 0.0f);
            size_t off = (size_t)t_abs * rows + r0;
            out[off] = add_residual ? (out[off] + v) : v;
        }
        unsigned int r1 = r0 + 16u;
        if (r1 < rows) {
            float v = acc1 + (bias ? __ldg(&bias[r1]) : 0.0f);
            size_t off = (size_t)t_abs * rows + r1;
            out[off] = add_residual ? (out[off] + v) : v;
        }
    }
}

// Splits `[n_tokens, 3 * vd]` QKV into `[n_tokens, vd]` Q, K, V and applies 2D split-half RoPE to Q and K.
// Grid: `(n_heads, n_tokens, 1)`, Block: `(head_dim / 2, 1, 1)`.
extern "C" __global__ void ds_vit_qkv_rope(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    unsigned int n_heads,
    unsigned int head_dim
) {
    unsigned int h = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int i = threadIdx.x;
    unsigned int half = head_dim >> 1;
    if (i >= half) return;

    unsigned int vd = n_heads * head_dim;
    size_t tok_qkv = (size_t)t * 3u * vd;
    size_t head_off = (size_t)h * head_dim;
    size_t dst_base = (size_t)t * vd + head_off;

    float c = __ldg(&cos_tbl[(size_t)t * half + i]);
    float s = __ldg(&sin_tbl[(size_t)t * half + i]);

    float q1 = __ldg(&qkv[tok_qkv + head_off + i]);
    float q2 = __ldg(&qkv[tok_qkv + head_off + half + i]);
    q_out[dst_base + i] = q1 * c - q2 * s;
    q_out[dst_base + half + i] = q2 * c + q1 * s;

    float k1 = __ldg(&qkv[tok_qkv + vd + head_off + i]);
    float k2 = __ldg(&qkv[tok_qkv + vd + head_off + half + i]);
    k_out[dst_base + i] = k1 * c - k2 * s;
    k_out[dst_base + half + i] = k2 * c + k1 * s;

    v_out[dst_base + i] = __ldg(&qkv[tok_qkv + 2u * vd + head_off + i]);
    v_out[dst_base + half + i] = __ldg(&qkv[tok_qkv + 2u * vd + head_off + half + i]);
}

// Warp-per-(head, query_token) full bidirectional FlashAttention for ViT (`head_dim <= 128`).
// Grid: `(n_heads, n_tokens, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_vit_attn(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    unsigned int n_tokens,
    unsigned int n_heads,
    unsigned int head_dim,
    float scale
) {
    unsigned int h = blockIdx.x;
    unsigned int qi = blockIdx.y;
    unsigned int lane = threadIdx.x;
    unsigned int vd = n_heads * head_dim;
    const float* q_ptr = q + (size_t)qi * vd + (size_t)h * head_dim;

    float qr[4];
    float acc[4];
    #pragma unroll
    for (unsigned int d = 0; d < 4u; ++d) {
        unsigned int idx = lane + d * 32u;
        qr[d] = (idx < head_dim) ? __ldg(&q_ptr[idx]) : 0.0f;
        acc[d] = 0.0f;
    }

    float m = -3.402823466e+38f;
    float l = 0.0f;

    for (unsigned int ki = 0; ki < n_tokens; ++ki) {
        const float* k_ptr = k + (size_t)ki * vd + (size_t)h * head_dim;
        const float* v_ptr = v + (size_t)ki * vd + (size_t)h * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (unsigned int d = 0; d < 4u; ++d) {
            unsigned int idx = lane + d * 32u;
            if (idx < head_dim) dot = fmaf(qr[d], __ldg(&k_ptr[idx]), dot);
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        float sc = dot * scale;
        float m_new = (ki == 0u) ? sc : fmaxf(m, sc);
        float alpha = (ki == 0u) ? 0.0f : expf(m - m_new);
        float p = expf(sc - m_new);
        l = fmaf(l, alpha, p);
        m = m_new;
        #pragma unroll
        for (unsigned int d = 0; d < 4u; ++d) {
            unsigned int idx = lane + d * 32u;
            if (idx < head_dim) {
                acc[d] = fmaf(acc[d], alpha, p * __ldg(&v_ptr[idx]));
            }
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* o_ptr = out + (size_t)qi * vd + (size_t)h * head_dim;
    #pragma unroll
    for (unsigned int d = 0; d < 4u; ++d) {
        unsigned int idx = lane + d * 32u;
        if (idx < head_dim) o_ptr[idx] = acc[d] * inv_l;
    }
}

__device__ __forceinline__ unsigned int ds_vit_pack_bf16x2(float lo, float hi) {
    unsigned int r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

// Blackwell BF16 Tensor Core GEMM (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) for ViT
// and Aligner linear projections: `out[n_tokens, rows] = x[n_tokens, cols] @ weight[rows, cols]^T + bias`.
// Each 256-thread block (8 warps = 4 M-warps x 2 N-warps) computes a 64-token x 64-row tile with
// BK = 32 through bank-conflict-free shared memory (`smem_x[64][40]`, `smem_w[64][40]`).
// Supports arbitrary `rows`, `cols`, and `n_tokens` (using vectorized `float4`/`uint4` loads when
// `cols % 8 == 0` and bounds-checked scalar loads otherwise).
// Grid: `(ceil(rows / 64), ceil(n_tokens / 64), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_vit_bf16_linear_tc(
    const unsigned short* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int n_tokens,
    unsigned int add_residual
) {
    __shared__ __align__(16) unsigned short smem_x[64][40];
    __shared__ __align__(16) unsigned short smem_w[64][40];

    unsigned int row_base = blockIdx.x * 64u;
    unsigned int tok_base = blockIdx.y * 64u;
    if (row_base >= rows || tok_base >= n_tokens) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int group = lane >> 2;
    unsigned int tin = lane & 3u;
    unsigned int warp_m = warp >> 1;   // 0..3 -> 16 tokens per warp
    unsigned int warp_n = warp & 1u;   // 0..1 -> 32 output rows per warp (4 n8 tiles)

    unsigned int ld_row = tid >> 2;    // 0..63
    unsigned int ld_seg = tid & 3u;    // 0..3 -> 8 cols per thread
    unsigned int x_abs_row = tok_base + ld_row;
    unsigned int w_abs_row = row_base + ld_row;
    bool aligned8 = (cols & 7u) == 0u;

    float acc[4][4];
    #pragma unroll
    for (unsigned int nt = 0u; nt < 4u; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    for (unsigned int c_base = 0u; c_base < cols; c_base += 32u) {
        unsigned int c_off = c_base + (ld_seg << 3);
        unsigned int* sx_u32 = reinterpret_cast<unsigned int*>(&smem_x[ld_row][ld_seg << 3]);
        unsigned int* sw_u32 = reinterpret_cast<unsigned int*>(&smem_w[ld_row][ld_seg << 3]);

        if (aligned8 && c_off + 8u <= cols) {
            if (x_abs_row < n_tokens) {
                const float4* xp4 = reinterpret_cast<const float4*>(x + (size_t)x_abs_row * cols + c_off);
                float4 v0 = __ldg(&xp4[0]);
                float4 v1 = __ldg(&xp4[1]);
                sx_u32[0] = ds_vit_pack_bf16x2(v0.x, v0.y);
                sx_u32[1] = ds_vit_pack_bf16x2(v0.z, v0.w);
                sx_u32[2] = ds_vit_pack_bf16x2(v1.x, v1.y);
                sx_u32[3] = ds_vit_pack_bf16x2(v1.z, v1.w);
            } else {
                sx_u32[0] = 0u; sx_u32[1] = 0u; sx_u32[2] = 0u; sx_u32[3] = 0u;
            }
            if (w_abs_row < rows) {
                uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight + (size_t)w_abs_row * cols + c_off));
                sw_u32[0] = wv.x; sw_u32[1] = wv.y; sw_u32[2] = wv.z; sw_u32[3] = wv.w;
            } else {
                sw_u32[0] = 0u; sw_u32[1] = 0u; sw_u32[2] = 0u; sw_u32[3] = 0u;
            }
        } else {
            #pragma unroll
            for (unsigned int j = 0u; j < 4u; ++j) {
                unsigned int c0 = c_off + (j << 1);
                unsigned int c1 = c0 + 1u;
                float x0 = (x_abs_row < n_tokens && c0 < cols) ? __ldg(&x[(size_t)x_abs_row * cols + c0]) : 0.0f;
                float x1 = (x_abs_row < n_tokens && c1 < cols) ? __ldg(&x[(size_t)x_abs_row * cols + c1]) : 0.0f;
                sx_u32[j] = ds_vit_pack_bf16x2(x0, x1);
                unsigned short w0 = (w_abs_row < rows && c0 < cols) ? __ldg(&weight[(size_t)w_abs_row * cols + c0]) : 0u;
                unsigned short w1 = (w_abs_row < rows && c1 < cols) ? __ldg(&weight[(size_t)w_abs_row * cols + c1]) : 0u;
                sw_u32[j] = (unsigned int)w0 | ((unsigned int)w1 << 16);
            }
        }
        __syncthreads();

        unsigned int m0 = warp_m * 16u + group;
        unsigned int m1 = m0 + 8u;
        #pragma unroll
        for (unsigned int kt = 0u; kt < 2u; ++kt) {
            unsigned int k0 = kt * 16u + (tin << 1);
            unsigned int k1 = k0 + 8u;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_x[m0][k0]);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_x[m1][k0]);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_x[m0][k1]);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_x[m1][k1]);
            #pragma unroll
            for (unsigned int nt = 0u; nt < 4u; ++nt) {
                unsigned int w_r = warp_n * 32u + nt * 8u + group;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_w[w_r][k0]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_w[w_r][k1]);
                ds_mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    unsigned int t0 = tok_base + warp_m * 16u + group;
    unsigned int t1 = t0 + 8u;
    #pragma unroll
    for (unsigned int nt = 0u; nt < 4u; ++nt) {
        unsigned int r0 = row_base + warp_n * 32u + nt * 8u + (tin << 1);
        unsigned int r1 = r0 + 1u;
        float b0 = (bias && r0 < rows) ? __ldg(&bias[r0]) : 0.0f;
        float b1 = (bias && r1 < rows) ? __ldg(&bias[r1]) : 0.0f;
        if (t0 < n_tokens) {
            if (r0 < rows) {
                size_t off = (size_t)t0 * rows + r0;
                float v = acc[nt][0] + b0;
                out[off] = add_residual ? (out[off] + v) : v;
            }
            if (r1 < rows) {
                size_t off = (size_t)t0 * rows + r1;
                float v = acc[nt][1] + b1;
                out[off] = add_residual ? (out[off] + v) : v;
            }
        }
        if (t1 < n_tokens) {
            if (r0 < rows) {
                size_t off = (size_t)t1 * rows + r0;
                float v = acc[nt][2] + b0;
                out[off] = add_residual ? (out[off] + v) : v;
            }
            if (r1 < rows) {
                size_t off = (size_t)t1 * rows + r1;
                float v = acc[nt][3] + b1;
                out[off] = add_residual ? (out[off] + v) : v;
            }
        }
    }
}

// Blackwell BF16 Tensor Core bidirectional FlashAttention-2 specialized for `head_dim == 64`
// (DeepSeek-V4.1 ViT: `hidden_size=1024`, `num_heads=16`, `head_dim=64`).
// Each 256-thread block covers `BM = 128` queries (8 warps x 16 rows) of one head and streams
// KV tiles of `BN = 32` tokens through bank-conflict-free `k_sh[32][72]` and `v_sh[64][40]`.
// Grid: `(num_heads, ceil(n_tokens / 128), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_vit_attn_tc_d64(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    unsigned int n_tokens,
    unsigned int num_heads,
    float scale
) {
    constexpr unsigned int D = 64u;
    constexpr unsigned int BM = 128u;
    constexpr unsigned int BN = 32u;

    __shared__ __align__(16) unsigned short k_sh[BN][72];
    __shared__ __align__(16) unsigned short v_sh[D][40];

    unsigned int head = blockIdx.x;
    unsigned int q_block_start = blockIdx.y * BM;
    if (q_block_start >= n_tokens) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int group = lane >> 2;
    unsigned int tin = lane & 3u;

    size_t token_stride = (size_t)num_heads * D;
    size_t head_off = (size_t)head * D;

    unsigned int q_row0 = q_block_start + warp * 16u + group;
    unsigned int q_row1 = q_row0 + 8u;
    const float* q_ptr0 = (q_row0 < n_tokens) ? (q + (size_t)q_row0 * token_stride + head_off) : nullptr;
    const float* q_ptr1 = (q_row1 < n_tokens) ? (q + (size_t)q_row1 * token_stride + head_off) : nullptr;

    // Load Q into MMA A-fragments once for the entire image (4 exact k16 tiles covering D = 64).
    unsigned int q_reg[4][4];
    #pragma unroll
    for (unsigned int kt = 0u; kt < 4u; ++kt) {
        unsigned int d_lo = kt * 16u + (tin << 1);
        unsigned int d_hi = d_lo + 8u;
        float a0_0 = q_ptr0 ? __ldg(&q_ptr0[d_lo]) : 0.0f;
        float a0_1 = q_ptr0 ? __ldg(&q_ptr0[d_lo + 1u]) : 0.0f;
        float a1_0 = q_ptr1 ? __ldg(&q_ptr1[d_lo]) : 0.0f;
        float a1_1 = q_ptr1 ? __ldg(&q_ptr1[d_lo + 1u]) : 0.0f;
        float a2_0 = q_ptr0 ? __ldg(&q_ptr0[d_hi]) : 0.0f;
        float a2_1 = q_ptr0 ? __ldg(&q_ptr0[d_hi + 1u]) : 0.0f;
        float a3_0 = q_ptr1 ? __ldg(&q_ptr1[d_hi]) : 0.0f;
        float a3_1 = q_ptr1 ? __ldg(&q_ptr1[d_hi + 1u]) : 0.0f;
        q_reg[kt][0] = ds_vit_pack_bf16x2(a0_0, a0_1);
        q_reg[kt][1] = ds_vit_pack_bf16x2(a1_0, a1_1);
        q_reg[kt][2] = ds_vit_pack_bf16x2(a2_0, a2_1);
        q_reg[kt][3] = ds_vit_pack_bf16x2(a3_0, a3_1);
    }

    float m0 = -INFINITY;
    float l0 = 0.0f;
    float m1 = -INFINITY;
    float l1 = 0.0f;
    float o_acc[8][4];
    #pragma unroll
    for (unsigned int dt = 0u; dt < 8u; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    // Cooperative K[32, 64] and V^T[64, 32] staging: 256 threads x 8 floats = exact 32 x 64 tile.
    unsigned int kv_row = tid >> 3;     // 0..31
    unsigned int kv_seg = tid & 7u;     // 0..7 -> 8 dims per thread (2 float4s)
    unsigned int kv_d0 = kv_seg << 3;

    for (unsigned int k_base = 0u; k_base < n_tokens; k_base += BN) {
        unsigned int k_tok = k_base + kv_row;
        unsigned int* ks_u32 = reinterpret_cast<unsigned int*>(&k_sh[kv_row][kv_d0]);
        if (k_tok < n_tokens) {
            const float4* kp4 = reinterpret_cast<const float4*>(k + (size_t)k_tok * token_stride + head_off + kv_d0);
            float4 k0 = __ldg(&kp4[0]);
            float4 k1 = __ldg(&kp4[1]);
            ks_u32[0] = ds_vit_pack_bf16x2(k0.x, k0.y);
            ks_u32[1] = ds_vit_pack_bf16x2(k0.z, k0.w);
            ks_u32[2] = ds_vit_pack_bf16x2(k1.x, k1.y);
            ks_u32[3] = ds_vit_pack_bf16x2(k1.z, k1.w);

            const float4* vp4 = reinterpret_cast<const float4*>(v + (size_t)k_tok * token_stride + head_off + kv_d0);
            float4 v0 = __ldg(&vp4[0]);
            float4 v1 = __ldg(&vp4[1]);
            unsigned int pv0 = ds_vit_pack_bf16x2(v0.x, v0.y);
            unsigned int pv1 = ds_vit_pack_bf16x2(v0.z, v0.w);
            unsigned int pv2 = ds_vit_pack_bf16x2(v1.x, v1.y);
            unsigned int pv3 = ds_vit_pack_bf16x2(v1.z, v1.w);
            v_sh[kv_d0 + 0u][kv_row] = (unsigned short)(pv0 & 0xffffu);
            v_sh[kv_d0 + 1u][kv_row] = (unsigned short)(pv0 >> 16);
            v_sh[kv_d0 + 2u][kv_row] = (unsigned short)(pv1 & 0xffffu);
            v_sh[kv_d0 + 3u][kv_row] = (unsigned short)(pv1 >> 16);
            v_sh[kv_d0 + 4u][kv_row] = (unsigned short)(pv2 & 0xffffu);
            v_sh[kv_d0 + 5u][kv_row] = (unsigned short)(pv2 >> 16);
            v_sh[kv_d0 + 6u][kv_row] = (unsigned short)(pv3 & 0xffffu);
            v_sh[kv_d0 + 7u][kv_row] = (unsigned short)(pv3 >> 16);
        } else {
            ks_u32[0] = 0u; ks_u32[1] = 0u; ks_u32[2] = 0u; ks_u32[3] = 0u;
            #pragma unroll
            for (unsigned int j = 0u; j < 8u; ++j) {
                v_sh[kv_d0 + j][kv_row] = 0u;
            }
        }
        __syncthreads();

        // S = Q @ K^T: 16 rows x 32 cols (4 n8 tiles, 4 exact k16 steps).
        float s_acc[4][4];
        #pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (unsigned int kt = 0u; kt < 4u; ++kt) {
            unsigned int k_off0 = kt * 16u + (tin << 1);
            unsigned int k_off1 = k_off0 + 8u;
            #pragma unroll
            for (unsigned int nt = 0u; nt < 4u; ++nt) {
                unsigned int k_row = nt * 8u + group;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&k_sh[k_row][k_off0]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&k_sh[k_row][k_off1]);
                ds_mma_m16n8k16_bf16(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1
                );
            }
        }

        float tile_m0 = -INFINITY;
        float tile_m1 = -INFINITY;
        #pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
            unsigned int col0 = k_base + nt * 8u + (tin << 1);
            unsigned int col1 = col0 + 1u;
            s_acc[nt][0] = (col0 < n_tokens) ? (s_acc[nt][0] * scale) : -INFINITY;
            s_acc[nt][1] = (col1 < n_tokens) ? (s_acc[nt][1] * scale) : -INFINITY;
            s_acc[nt][2] = (col0 < n_tokens) ? (s_acc[nt][2] * scale) : -INFINITY;
            s_acc[nt][3] = (col1 < n_tokens) ? (s_acc[nt][3] * scale) : -INFINITY;
            tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

        float new_m0 = fmaxf(m0, tile_m0);
        float new_m1 = fmaxf(m1, tile_m1);
        float alpha0 = expf(m0 - new_m0);
        float alpha1 = expf(m1 - new_m1);
        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (unsigned int dt = 0u; dt < 8u; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        float tile_l0 = 0.0f;
        float tile_l1 = 0.0f;
        float p_val[4][4];
        #pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
            p_val[nt][0] = expf(s_acc[nt][0] - new_m0);
            p_val[nt][1] = expf(s_acc[nt][1] - new_m0);
            p_val[nt][2] = expf(s_acc[nt][2] - new_m1);
            p_val[nt][3] = expf(s_acc[nt][3] - new_m1);
            tile_l0 += p_val[nt][0] + p_val[nt][1];
            tile_l1 += p_val[nt][2] + p_val[nt][3];
        }
        tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
        tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
        tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
        tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);
        l0 += tile_l0;
        l1 += tile_l1;
        m0 = new_m0;
        m1 = new_m1;

        unsigned int p_a[2][4];
        p_a[0][0] = ds_vit_pack_bf16x2(p_val[0][0], p_val[0][1]);
        p_a[0][1] = ds_vit_pack_bf16x2(p_val[0][2], p_val[0][3]);
        p_a[0][2] = ds_vit_pack_bf16x2(p_val[1][0], p_val[1][1]);
        p_a[0][3] = ds_vit_pack_bf16x2(p_val[1][2], p_val[1][3]);
        p_a[1][0] = ds_vit_pack_bf16x2(p_val[2][0], p_val[2][1]);
        p_a[1][1] = ds_vit_pack_bf16x2(p_val[2][2], p_val[2][3]);
        p_a[1][2] = ds_vit_pack_bf16x2(p_val[3][0], p_val[3][1]);
        p_a[1][3] = ds_vit_pack_bf16x2(p_val[3][2], p_val[3][3]);

        // O += P @ V: 16 rows x 64 cols (8 exact n8 tiles, 2 k16 steps).
        #pragma unroll
        for (unsigned int kp = 0u; kp < 2u; ++kp) {
            unsigned int v_off0 = kp * 16u + (tin << 1);
            unsigned int v_off1 = v_off0 + 8u;
            #pragma unroll
            for (unsigned int dt = 0u; dt < 8u; ++dt) {
                unsigned int d_row = dt * 8u + group;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][v_off0]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][v_off1]);
                ds_mma_m16n8k16_bf16(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    p_a[kp][0], p_a[kp][1], p_a[kp][2], p_a[kp][3], b0, b1
                );
            }
        }
        __syncthreads();
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (q_row0 < n_tokens) {
        float* dst0 = out + (size_t)q_row0 * token_stride + head_off;
        #pragma unroll
        for (unsigned int dt = 0u; dt < 8u; ++dt) {
            unsigned int d = dt * 8u + (tin << 1);
            dst0[d] = o_acc[dt][0] * inv0;
            dst0[d + 1u] = o_acc[dt][1] * inv0;
        }
    }
    if (q_row1 < n_tokens) {
        float* dst1 = out + (size_t)q_row1 * token_stride + head_off;
        #pragma unroll
        for (unsigned int dt = 0u; dt < 8u; ++dt) {
            unsigned int d = dt * 8u + (tin << 1);
            dst1[d] = o_acc[dt][2] * inv1;
            dst1[d + 1u] = o_acc[dt][3] * inv1;
        }
    }
}

// SwiGLU activation for ViT MLP: `gate_up` is `[n_tokens, 2 * inter]`, writes `act[n_tokens, inter]`.
// Grid: `(ceil(inter / 256), n_tokens, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_vit_swiglu(
    const float* __restrict__ gate_up,
    float* __restrict__ act,
    unsigned int inter
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (i >= inter) return;
    const float* row = gate_up + (size_t)t * (2u * inter);
    float g = row[i];
    float u = row[inter + i];
    act[(size_t)t * inter + i] = (g / (1.0f + expf(-g))) * u;
}

// Aligner zero-padded `r x r` spatial unfold in `(c, dr, dc)` order matching `F.unfold(x.permute(2,0,1))`.
// Grid: `(ceil((vd * r * r) / 256), n_llm_h * n_llm_w, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_vit_aligner_unfold(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int n_vit_h,
    unsigned int n_vit_w,
    unsigned int n_llm_w,
    unsigned int vd,
    unsigned int r
) {
    unsigned int rr = r * r;
    unsigned int total_cols = vd * rr;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int blk = blockIdx.y;
    if (col >= total_cols) return;

    unsigned int bh = blk / n_llm_w;
    unsigned int bw = blk % n_llm_w;
    unsigned int c = col / rr;
    unsigned int rem = col % rr;
    unsigned int dr = rem / r;
    unsigned int dc = rem % r;

    unsigned int ih = bh * r + dr;
    unsigned int iw = bw * r + dc;
    float val = 0.0f;
    if (ih < n_vit_h && iw < n_vit_w) {
        val = x[((size_t)ih * n_vit_w + iw) * vd + c];
    }
    out[(size_t)blk * total_cols + col] = val;
}

// In-place exact GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`).
// Grid: `(ceil(n / 256), 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_vit_gelu_exact_inplace(float* x, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

// ---------------------------------------------------------------------------
// Device-side grouped / deduplicated MXFP4 routed MoE for batched prefill,
// DSpark verify (`B=6`), and DSpark draft (`B=5`).
// Streams each hit expert's MXFP4 weights ONCE across all tokens in the batch.
// ---------------------------------------------------------------------------

// Groups all local `(tok, slot)` hits in `chosen_ids[0..batch*top_k]` by `local_e`.
// Grid: `(1, 1, 1)`, Block: `(1, 1, 1)`. Supports `batch * top_k <= 512`.
extern "C" __global__ void ds_moe_group_tokens(
    const unsigned int* __restrict__ chosen_ids,
    unsigned int batch,
    unsigned int top_k,
    unsigned int expert_offset,
    unsigned int local_experts,
    unsigned int* __restrict__ grp_expert,
    unsigned int* __restrict__ grp_start,
    unsigned int* __restrict__ grp_count,
    unsigned int* __restrict__ grp_slots,
    unsigned int* __restrict__ grp_num
) {
    __shared__ unsigned int counts[512];
    __shared__ unsigned int bucket[512];
    __shared__ unsigned int cursors[512];
    __shared__ unsigned short expert_to_grp[512];
    unsigned int ng = 0u;
    unsigned int total_slots = batch * top_k;
    for (unsigned int i = 0u; i < total_slots; ++i) {
        counts[i] = 0u;
        bucket[i] = 0xffffffffu;
    }
    bool use_lut = (local_experts <= 512u);
    if (use_lut) {
        for (unsigned int e = 0u; e < local_experts; ++e) {
            expert_to_grp[e] = 0xffffu;
        }
    }

    for (unsigned int tok = 0u; tok < batch; ++tok) {
        for (unsigned int slot = 0u; slot < top_k; ++slot) {
            unsigned int idx = tok * top_k + slot;
            unsigned int ei = chosen_ids[idx];
            if (ei < expert_offset || ei >= expert_offset + local_experts) continue;
            unsigned int le = ei - expert_offset;
            unsigned int g;
            if (use_lut) {
                unsigned short mapped = expert_to_grp[le];
                if (mapped == 0xffffu) {
                    g = ng++;
                    expert_to_grp[le] = (unsigned short)g;
                    grp_expert[g] = le;
                } else {
                    g = (unsigned int)mapped;
                }
            } else {
                g = 0u;
                for (; g < ng; ++g) {
                    if (grp_expert[g] == le) break;
                }
                if (g == ng) {
                    grp_expert[ng] = le;
                    ng++;
                }
            }
            bucket[idx] = g;
            counts[g]++;
        }
    }

    unsigned int off = 0u;
    for (unsigned int g = 0u; g < ng; ++g) {
        grp_start[g] = off;
        grp_count[g] = counts[g];
        cursors[g] = off;
        off += counts[g];
    }
    for (unsigned int tok = 0u; tok < batch; ++tok) {
        for (unsigned int slot = 0u; slot < top_k; ++slot) {
            unsigned int idx = tok * top_k + slot;
            unsigned int g = bucket[idx];
            if (g == 0xffffffffu) continue;
            grp_slots[cursors[g]++] = (tok << 8) | slot;
        }
    }
    grp_num[0] = ng;
}

// Grouped MXFP4 gate+up+SwiGLU: loads `w1`/`w3` weights ONCE per unique hit expert per sub-batch of 8 tokens.
// Grid: `((inter + 3) / 4, max_groups, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_mxfp4_gate_up_silu_grouped(
    const uint64_t* w1_codes_ptrs,
    const uint64_t* w1_scales_ptrs,
    const uint64_t* w3_codes_ptrs,
    const uint64_t* w3_scales_ptrs,
    const float* x_q,
    const float* chosen_weights,
    const unsigned int* grp_expert,
    const unsigned int* grp_start,
    const unsigned int* grp_count,
    const unsigned int* grp_slots,
    const unsigned int* grp_num,
    float* moe_act,
    unsigned int inter,
    unsigned int hidden,
    unsigned int top_k,
    float limit
) {
    unsigned int g = blockIdx.y;
    if (g >= grp_num[0]) return;
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= inter) return;

    unsigned int local_e = grp_expert[g];
    unsigned int start = grp_start[g];
    unsigned int cnt = grp_count[g];
    unsigned int lane = threadIdx.x;
    unsigned int blocks = hidden >> 5;
    size_t code_row_off = (size_t)row * (hidden >> 1);
    size_t scale_row_off = (size_t)row * blocks;

    const uint4* w1c = reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned char*>(w1_codes_ptrs[local_e]) + code_row_off);
    const unsigned char* w1s = reinterpret_cast<const unsigned char*>(w1_scales_ptrs[local_e]) + scale_row_off;
    const uint4* w3c = reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned char*>(w3_codes_ptrs[local_e]) + code_row_off);
    const unsigned char* w3s = reinterpret_cast<const unsigned char*>(w3_scales_ptrs[local_e]) + scale_row_off;

    if (cnt == 1u) {
        unsigned int packed = grp_slots[start];
        unsigned int tok = packed >> 8;
        unsigned int slot = packed & 0xffu;
        const float4* x4 = reinterpret_cast<const float4*>(x_q + (size_t)tok * hidden);
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (unsigned int b = lane; b < blocks; b += 32u) {
            const float4* xb = x4 + (b << 3);
            float s1 = ds_e8m0_to_f32(__ldg(&w1s[b]));
            float s3 = ds_e8m0_to_f32(__ldg(&w3s[b]));
            uint4 c1 = __ldg(&w1c[b]);
            uint4 c3 = __ldg(&w3c[b]);
            acc_g = fmaf(ds_dot_mxfp4_block32(c1, xb), s1, acc_g);
            acc_u = fmaf(ds_dot_mxfp4_block32(c3, xb), s3, acc_u);
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
            acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
        }
        if (lane == 0u) {
            unsigned int slot_g = tok * top_k + slot;
            float gv = fminf(acc_g, limit);
            float uv = fmaxf(-limit, fminf(acc_u, limit));
            float silu = gv / (1.0f + expf(-gv));
            moe_act[(size_t)slot_g * inter + row] = silu * uv * chosen_weights[slot_g];
        }
        return;
    }

    for (unsigned int base = 0u; base < cnt; base += 8u) {
        unsigned int sub = (cnt - base < 8u) ? (cnt - base) : 8u;
        unsigned int toks[8];
        unsigned int slots[8];
        float acc_g[8];
        float acc_u[8];
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            if (k < sub) {
                unsigned int packed = grp_slots[start + base + k];
                toks[k] = packed >> 8;
                slots[k] = packed & 0xffu;
            } else {
                toks[k] = 0u;
                slots[k] = 0u;
            }
            acc_g[k] = 0.0f;
            acc_u[k] = 0.0f;
        }

        for (unsigned int b = lane; b < blocks; b += 32u) {
            float s1 = ds_e8m0_to_f32(__ldg(&w1s[b]));
            float s3 = ds_e8m0_to_f32(__ldg(&w3s[b]));
            uint4 c1 = __ldg(&w1c[b]);
            uint4 c3 = __ldg(&w3c[b]);
            for (unsigned int k = 0u; k < sub; ++k) {
                const float4* xb = reinterpret_cast<const float4*>(x_q + (size_t)toks[k] * hidden) + (b << 3);
                acc_g[k] = fmaf(ds_dot_mxfp4_block32(c1, xb), s1, acc_g[k]);
                acc_u[k] = fmaf(ds_dot_mxfp4_block32(c3, xb), s3, acc_u[k]);
            }
        }

        for (unsigned int k = 0u; k < sub; ++k) {
            float ag = acc_g[k];
            float au = acc_u[k];
            for (int off = 16; off > 0; off >>= 1) {
                ag += __shfl_xor_sync(0xffffffffu, ag, off);
                au += __shfl_xor_sync(0xffffffffu, au, off);
            }
            if (lane == 0u) {
                unsigned int slot_g = toks[k] * top_k + slots[k];
                float gv = fminf(ag, limit);
                float uv = fmaxf(-limit, fminf(au, limit));
                float silu = gv / (1.0f + expf(-gv));
                moe_act[(size_t)slot_g * inter + row] = silu * uv * chosen_weights[slot_g];
            }
        }
    }
}

// Grouped MXFP4 down-projection: loads `w2` weights ONCE per unique hit expert, writing per-slot
// partials to `moe_partials[(tok * top_k + slot) * hidden + row]` for deterministic summation.
// Grid: `((hidden + 3) / 4, max_groups, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_mxfp4_down_grouped(
    const uint64_t* w2_codes_ptrs,
    const uint64_t* w2_scales_ptrs,
    const float* moe_act,
    const unsigned int* grp_expert,
    const unsigned int* grp_start,
    const unsigned int* grp_count,
    const unsigned int* grp_slots,
    const unsigned int* grp_num,
    float* moe_partials,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k
) {
    unsigned int g = blockIdx.y;
    if (g >= grp_num[0]) return;
    unsigned int row = blockIdx.x * 4u + threadIdx.y;
    if (row >= hidden) return;

    unsigned int local_e = grp_expert[g];
    unsigned int start = grp_start[g];
    unsigned int cnt = grp_count[g];
    unsigned int lane = threadIdx.x;
    unsigned int blocks = inter >> 5;
    size_t code_row_off = (size_t)row * (inter >> 1);
    size_t scale_row_off = (size_t)row * blocks;

    const uint4* w2c = reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned char*>(w2_codes_ptrs[local_e]) + code_row_off);
    const unsigned char* w2s = reinterpret_cast<const unsigned char*>(w2_scales_ptrs[local_e]) + scale_row_off;

    if (cnt == 1u) {
        unsigned int packed = grp_slots[start];
        unsigned int slot_g = (packed >> 8) * top_k + (packed & 0xffu);
        const float4* a4 = reinterpret_cast<const float4*>(moe_act + (size_t)slot_g * inter);
        float acc = 0.0f;
        for (unsigned int b = lane; b < blocks; b += 32u) {
            float s2 = ds_e8m0_to_f32(__ldg(&w2s[b]));
            uint4 c2 = __ldg(&w2c[b]);
            acc = fmaf(ds_dot_mxfp4_block32(c2, a4 + (b << 3)), s2, acc);
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0u) {
            moe_partials[(size_t)slot_g * hidden + row] = acc;
        }
        return;
    }

    for (unsigned int base = 0u; base < cnt; base += 8u) {
        unsigned int sub = (cnt - base < 8u) ? (cnt - base) : 8u;
        unsigned int slot_gs[8];
        float acc[8];
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            if (k < sub) {
                unsigned int packed = grp_slots[start + base + k];
                slot_gs[k] = (packed >> 8) * top_k + (packed & 0xffu);
            } else {
                slot_gs[k] = 0u;
            }
            acc[k] = 0.0f;
        }

        for (unsigned int b = lane; b < blocks; b += 32u) {
            float s2 = ds_e8m0_to_f32(__ldg(&w2s[b]));
            uint4 c2 = __ldg(&w2c[b]);
            for (unsigned int k = 0u; k < sub; ++k) {
                const float4* ab = reinterpret_cast<const float4*>(moe_act + (size_t)slot_gs[k] * inter) + (b << 3);
                acc[k] = fmaf(ds_dot_mxfp4_block32(c2, ab), s2, acc[k]);
            }
        }

        for (unsigned int k = 0u; k < sub; ++k) {
            float a = acc[k];
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_xor_sync(0xffffffffu, a, off);
            }
            if (lane == 0u) {
                moe_partials[(size_t)slot_gs[k] * hidden + row] = a;
            }
        }
    }
}

// 8-lane-per-row (4 rows/warp, 16 rows/CTA) grouped MXFP4 down-projection for narrow `inter`
// (e.g., TP=3 sharded `inter = 768` -> 24 blocks / 8 lanes = 3 exact iterations, 100% lane utilization).
// Grid: `((hidden + 15) / 16, max_groups, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void ds_mxfp4_down_grouped_8lane(
    const uint64_t* w2_codes_ptrs,
    const uint64_t* w2_scales_ptrs,
    const float* __restrict__ moe_act,
    const unsigned int* __restrict__ grp_expert,
    const unsigned int* __restrict__ grp_start,
    const unsigned int* __restrict__ grp_count,
    const unsigned int* __restrict__ grp_slots,
    const unsigned int* __restrict__ grp_num,
    float* __restrict__ moe_partials,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k
) {
    unsigned int g = blockIdx.y;
    if (g >= grp_num[0]) return;
    unsigned int lane_in_row = threadIdx.x & 7u;
    unsigned int row_in_warp = threadIdx.x >> 3;
    unsigned int row = blockIdx.x * 16u + threadIdx.y * 4u + row_in_warp;
    if (row >= hidden) return;

    unsigned int local_e = grp_expert[g];
    unsigned int start = grp_start[g];
    unsigned int cnt = grp_count[g];
    unsigned int blocks = inter >> 5;
    size_t code_row_off = (size_t)row * (inter >> 1);
    size_t scale_row_off = (size_t)row * blocks;

    const uint4* w2c = reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned char*>(w2_codes_ptrs[local_e]) + code_row_off);
    const unsigned char* w2s = reinterpret_cast<const unsigned char*>(w2_scales_ptrs[local_e]) + scale_row_off;

    if (cnt == 1u) {
        unsigned int packed = grp_slots[start];
        unsigned int slot_g = (packed >> 8) * top_k + (packed & 0xffu);
        const float4* a4 = reinterpret_cast<const float4*>(moe_act + (size_t)slot_g * inter);
        float acc = 0.0f;
        for (unsigned int b = lane_in_row; b < blocks; b += 8u) {
            float s2 = ds_e8m0_to_f32(__ldg(&w2s[b]));
            uint4 c2 = __ldg(&w2c[b]);
            acc = fmaf(ds_dot_mxfp4_block32(c2, a4 + (b << 3)), s2, acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (lane_in_row == 0u) {
            moe_partials[(size_t)slot_g * hidden + row] = acc;
        }
        return;
    }

    if (cnt == 2u) {
        unsigned int p0 = grp_slots[start];
        unsigned int p1 = grp_slots[start + 1u];
        unsigned int sg0 = (p0 >> 8) * top_k + (p0 & 0xffu);
        unsigned int sg1 = (p1 >> 8) * top_k + (p1 & 0xffu);
        const float4* a4_0 = reinterpret_cast<const float4*>(moe_act + (size_t)sg0 * inter);
        const float4* a4_1 = reinterpret_cast<const float4*>(moe_act + (size_t)sg1 * inter);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (unsigned int b = lane_in_row; b < blocks; b += 8u) {
            float s2 = ds_e8m0_to_f32(__ldg(&w2s[b]));
            uint4 c2 = __ldg(&w2c[b]);
            acc0 = fmaf(ds_dot_mxfp4_block32(c2, a4_0 + (b << 3)), s2, acc0);
            acc1 = fmaf(ds_dot_mxfp4_block32(c2, a4_1 + (b << 3)), s2, acc1);
        }
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        if (lane_in_row == 0u) {
            moe_partials[(size_t)sg0 * hidden + row] = acc0;
            moe_partials[(size_t)sg1 * hidden + row] = acc1;
        }
        return;
    }

    for (unsigned int base = 0u; base < cnt; base += 8u) {
        unsigned int sub = (cnt - base < 8u) ? (cnt - base) : 8u;
        unsigned int slot_gs[8];
        float acc[8];
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            if (k < sub) {
                unsigned int packed = grp_slots[start + base + k];
                slot_gs[k] = (packed >> 8) * top_k + (packed & 0xffu);
            } else {
                slot_gs[k] = 0u;
            }
            acc[k] = 0.0f;
        }

        for (unsigned int b = lane_in_row; b < blocks; b += 8u) {
            float s2 = ds_e8m0_to_f32(__ldg(&w2s[b]));
            uint4 c2 = __ldg(&w2c[b]);
            for (unsigned int k = 0u; k < sub; ++k) {
                const float4* ab = reinterpret_cast<const float4*>(moe_act + (size_t)slot_gs[k] * inter) + (b << 3);
                acc[k] = fmaf(ds_dot_mxfp4_block32(c2, ab), s2, acc[k]);
            }
        }

        for (unsigned int k = 0u; k < sub; ++k) {
            float a = acc[k];
            a += __shfl_xor_sync(0xffffffffu, a, 4);
            a += __shfl_xor_sync(0xffffffffu, a, 2);
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            if (lane_in_row == 0u) {
                moe_partials[(size_t)slot_gs[k] * hidden + row] = a;
            }
        }
    }
}

// Deterministically sums active local routed partials in ascending slot order into `moe_out[tok, row]`.
// Grid: `(ceil(hidden / 256), batch, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_moe_sum_partials(
    const float* __restrict__ moe_partials,
    const unsigned int* __restrict__ chosen_ids,
    float* __restrict__ moe_out,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int expert_offset,
    unsigned int local_experts
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= hidden) return;
    unsigned int tok = blockIdx.y;
    const unsigned int* ids = chosen_ids + (size_t)tok * top_k;
    float total = 0.0f;
    for (unsigned int slot = 0u; slot < top_k; ++slot) {
        unsigned int ei = ids[slot];
        if (ei < expert_offset || ei >= expert_offset + local_experts) continue;
        unsigned int slot_g = tok * top_k + slot;
        total += moe_partials[(size_t)slot_g * hidden + row];
    }
    moe_out[(size_t)tok * hidden + row] = total;
}

// ============================================================================
// Wave 5: Hardware Blackwell (`sm_121a`) Tensor Core Prefill & MoE Kernels
// ============================================================================

__device__ __forceinline__ unsigned short ds_f32_to_bf16_rne(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (unsigned short)((u | 0x00400000u) >> 16);
    }
    unsigned int r = u + 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(r >> 16);
}

__device__ __forceinline__ float ds_swiglu_capped(float g, float u, float limit) {
    float gc = fminf(g, limit);
    float uc = fminf(fmaxf(u, -limit), limit);
    return (gc / (1.0f + expf(-gc))) * uc;
}

// Unpack 4 packed MXFP4 E2M1 nibbles (low 16 bits of `w`) into 4 bytes each shifted left by 2
// for Blackwell `kind::mxf8f6f4` `e2m1` MMA operands.
__device__ __forceinline__ unsigned int ds_unpack4_e2m1_mxf8f6f4(unsigned int w16) {
    unsigned int lo = (w16 & 0x0f0fu) << 2;
    unsigned int hi = (w16 & 0xf0f0u) >> 2;
    return __byte_perm(lo, hi, 0x5140);
}

// Hardware Blackwell (`sm_121a`) block-scaled MXFP4 (E2M1) x FP8 (E4M3) -> FP32 MMA (`m16n8k32`, UE8M0 block-32).
// With `bidA=0, tidA=0`: lane `(lane & 3) == 0` holds `r0`'s UE8M0 byte in byte 0 of `sfa`,
// lane `(lane & 3) == 1` holds `r1`'s UE8M0 byte in byte 0 of `sfa`; `sfb` byte 0 holds col `g`'s scale.
__device__ __forceinline__ void ds_mma_mxf4_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sfa, unsigned int sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
}

// Parallel 512-thread counting-sort grouper for active local routed `(tok, slot)` assignments.
// Supports up to 512 local experts and arbitrary `batch * top_k` slots; packs `(tok << 8) | slot`.
// Grid: `(1, 1, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ void ds_moe_group_tokens_par(
    const unsigned int* __restrict__ chosen_ids,
    unsigned int batch,
    unsigned int top_k,
    unsigned int expert_offset,
    unsigned int local_experts,
    unsigned int* __restrict__ grp_expert,
    unsigned int* __restrict__ grp_start,
    unsigned int* __restrict__ grp_count,
    unsigned int* __restrict__ grp_slots,
    unsigned int* __restrict__ num_groups_out
) {
    __shared__ unsigned int sh_cnt[512];
    __shared__ unsigned int sh_cur[512];
    unsigned int tid = threadIdx.x;
    sh_cnt[tid] = 0u;
    __syncthreads();

    unsigned int total = batch * top_k;
    for (unsigned int i = tid; i < total; i += 512u) {
        unsigned int ei = chosen_ids[i];
        if (ei >= expert_offset && ei < expert_offset + local_experts) {
            atomicAdd(&sh_cnt[ei - expert_offset], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        unsigned int ng = 0u;
        unsigned int cursor = 0u;
        for (unsigned int le = 0u; le < local_experts; ++le) {
            unsigned int c = sh_cnt[le];
            if (c > 0u) {
                grp_expert[ng] = le;
                grp_start[ng] = cursor;
                grp_count[ng] = c;
                sh_cur[le] = cursor;
                cursor += c;
                ng += 1u;
            }
        }
        *num_groups_out = ng;
    }
    __syncthreads();

    for (unsigned int i = tid; i < total; i += 512u) {
        unsigned int ei = chosen_ids[i];
        if (ei >= expert_offset && ei < expert_offset + local_experts) {
            unsigned int dst = atomicAdd(&sh_cur[ei - expert_offset], 1u);
            unsigned int tok = i / top_k;
            unsigned int slot = i - tok * top_k;
            grp_slots[dst] = (tok << 8) | slot;
        }
    }
}

// Quantize active local `moe_act[batch, top_k, inter]` directly into packed FP8 E4M3 + UE8M0 byte scales.
// Grid: `(inter / 32, top_k, batch)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_act_quant_fp8_pack_routed(
    const float* __restrict__ moe_act,
    const unsigned int* __restrict__ chosen_ids,
    unsigned char* __restrict__ out_e4m3,
    unsigned char* __restrict__ out_scales,
    unsigned int inter,
    unsigned int top_k,
    unsigned int expert_offset,
    unsigned int local_experts
) {
    unsigned int tok = blockIdx.z;
    unsigned int slot = blockIdx.y;
    unsigned int ei = chosen_ids[(size_t)tok * top_k + slot];
    if (ei < expert_offset || ei >= expert_offset + local_experts) return;

    unsigned int g = blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int flat = tok * top_k + slot;
    size_t idx = (size_t)flat * inter + g * 32u + lane;
    float v = __ldg(&moe_act[idx]);
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float scale = ds_ue8m0_ceil_f32(fmaxf(amax, 1e-4f) / 448.0f);
    out_e4m3[idx] = ds_f32_to_e4m3_u8(v / scale);
    if (lane == 0u) {
        out_scales[(size_t)flat * (inter >> 5) + g] = ds_f32_pow2_to_ue8m0(scale);
    }
}

// Native `sm_121a` hardware block-scaled MXFP4 x FP8 Tensor Core grouped gate + up + capped SwiGLU.
// Processes up to 24 tokens per expert weight stream (`3` n=8 tiles in registers) with coalesced
// 128-bit `uint4` K=128 weight loads (`hidden` divisible by 128).
// Grid: `(ceil(inter / 64), max_groups, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_mxfp4_fp8_tc_gate_up_silu_grouped(
    const unsigned char* const* __restrict__ w1_codes_ptrs,
    const unsigned char* const* __restrict__ w1_scales_ptrs,
    const unsigned char* const* __restrict__ w3_codes_ptrs,
    const unsigned char* const* __restrict__ w3_scales_ptrs,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    const float* __restrict__ chosen_weights,
    const unsigned int* __restrict__ grp_expert,
    const unsigned int* __restrict__ grp_start,
    const unsigned int* __restrict__ grp_count,
    const unsigned int* __restrict__ grp_slots,
    const unsigned int* __restrict__ num_groups_ptr,
    float* __restrict__ moe_act,
    unsigned int inter,
    unsigned int hidden,
    unsigned int top_k,
    float swiglu_limit
) {
    unsigned int grp = blockIdx.y;
    if (grp >= *num_groups_ptr) return;
    unsigned int cnt = grp_count[grp];
    unsigned int start = grp_start[grp];
    unsigned int local_e = grp_expert[grp];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;
    unsigned int grp_base = lane & ~3u;
    unsigned int k4 = t << 2;

    unsigned int row_base = blockIdx.x * 64u + warp * 16u;
    if (row_base >= inter) return;
    unsigned int r0 = row_base + g;
    unsigned int r1 = r0 + 8u;
    bool has0 = r0 < inter;
    bool has1 = r1 < inter;

    unsigned int half_h = hidden >> 1;
    unsigned int sb = hidden >> 5;
    const unsigned char* w1c = w1_codes_ptrs[local_e];
    const unsigned char* w1s = w1_scales_ptrs[local_e];
    const unsigned char* w3c = w3_codes_ptrs[local_e];
    const unsigned char* w3s = w3_scales_ptrs[local_e];
    const uint4* w1c0 = has0 ? reinterpret_cast<const uint4*>(w1c + (size_t)r0 * half_h) : nullptr;
    const uint4* w1c1 = has1 ? reinterpret_cast<const uint4*>(w1c + (size_t)r1 * half_h) : nullptr;
    const unsigned int* w1s0 = has0 ? reinterpret_cast<const unsigned int*>(w1s + (size_t)r0 * sb) : nullptr;
    const unsigned int* w1s1 = has1 ? reinterpret_cast<const unsigned int*>(w1s + (size_t)r1 * sb) : nullptr;
    const uint4* w3c0 = has0 ? reinterpret_cast<const uint4*>(w3c + (size_t)r0 * half_h) : nullptr;
    const uint4* w3c1 = has1 ? reinterpret_cast<const uint4*>(w3c + (size_t)r1 * half_h) : nullptr;
    const unsigned int* w3s0 = has0 ? reinterpret_cast<const unsigned int*>(w3s + (size_t)r0 * sb) : nullptr;
    const unsigned int* w3s1 = has1 ? reinterpret_cast<const unsigned int*>(w3s + (size_t)r1 * sb) : nullptr;

    for (unsigned int toff = 0u; toff < cnt; toff += 24u) {
        unsigned int n_tok = (cnt - toff < 24u) ? (cnt - toff) : 24u;
        bool has_n1 = n_tok > 8u;
        bool has_n2 = n_tok > 16u;

        bool v0 = g < n_tok;
        bool v1 = has_n1 && (8u + g < n_tok);
        bool v2 = has_n2 && (16u + g < n_tok);
        unsigned int tok0 = v0 ? (grp_slots[start + toff + g] >> 8) : 0u;
        unsigned int tok1 = v1 ? (grp_slots[start + toff + 8u + g] >> 8) : 0u;
        unsigned int tok2 = v2 ? (grp_slots[start + toff + 16u + g] >> 8) : 0u;

        const unsigned char* x0_ptr = v0 ? (x_e4m3 + (size_t)tok0 * hidden) : nullptr;
        const unsigned char* x1_ptr = v1 ? (x_e4m3 + (size_t)tok1 * hidden) : nullptr;
        const unsigned char* x2_ptr = v2 ? (x_e4m3 + (size_t)tok2 * hidden) : nullptr;
        const float4* xs0_ptr = v0 ? reinterpret_cast<const float4*>(x_scales + (size_t)tok0 * sb) : nullptr;
        const float4* xs1_ptr = v1 ? reinterpret_cast<const float4*>(x_scales + (size_t)tok1 * sb) : nullptr;
        const float4* xs2_ptr = v2 ? reinterpret_cast<const float4*>(x_scales + (size_t)tok2 * sb) : nullptr;

        float g0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float g1[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float g2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (unsigned int kb4 = 0u; kb4 < (sb >> 2); ++kb4) {
            unsigned int kb_base = kb4 << 2;
            uint4 p1_0 = has0 ? __ldg(&w1c0[kb_base + t]) : make_uint4(0u, 0u, 0u, 0u);
            uint4 p1_1 = has1 ? __ldg(&w1c1[kb_base + t]) : make_uint4(0u, 0u, 0u, 0u);
            uint4 p3_0 = has0 ? __ldg(&w3c0[kb_base + t]) : make_uint4(0u, 0u, 0u, 0u);
            uint4 p3_1 = has1 ? __ldg(&w3c1[kb_base + t]) : make_uint4(0u, 0u, 0u, 0u);
            unsigned int s1_0_4 = has0 ? __ldg(&w1s0[kb4]) : 0x7f7f7f7fu;
            unsigned int s1_1_4 = has1 ? __ldg(&w1s1[kb4]) : 0x7f7f7f7fu;
            unsigned int s3_0_4 = has0 ? __ldg(&w3s0[kb4]) : 0x7f7f7f7fu;
            unsigned int s3_1_4 = has1 ? __ldg(&w3s1[kb4]) : 0x7f7f7f7fu;
            unsigned int sx0_4 = v0 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs0_ptr[kb4])) : 0x7f7f7f7fu;
            unsigned int sx1_4 = v1 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs1_ptr[kb4])) : 0x7f7f7f7fu;
            unsigned int sx2_4 = v2 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs2_ptr[kb4])) : 0x7f7f7f7fu;

            #pragma unroll
            for (unsigned int sub = 0u; sub < 4u; ++sub) {
                unsigned int src = grp_base + sub;
                unsigned int kb = kb_base + sub;
                unsigned int k_off = kb << 5;
                unsigned int sh = (t & 1u) << 4;

                unsigned int w1_0_lo = __shfl_sync(0xffffffffu, p1_0.x, src);
                unsigned int w1_0_md = __shfl_sync(0xffffffffu, p1_0.y, src);
                unsigned int w1_0_hi = __shfl_sync(0xffffffffu, p1_0.z, src);
                unsigned int w1_0_tp = __shfl_sync(0xffffffffu, p1_0.w, src);
                unsigned int w1_1_lo = __shfl_sync(0xffffffffu, p1_1.x, src);
                unsigned int w1_1_md = __shfl_sync(0xffffffffu, p1_1.y, src);
                unsigned int w1_1_hi = __shfl_sync(0xffffffffu, p1_1.z, src);
                unsigned int w1_1_tp = __shfl_sync(0xffffffffu, p1_1.w, src);
                unsigned int a1_0 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w1_0_lo : w1_0_md) >> sh);
                unsigned int a1_1 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w1_1_lo : w1_1_md) >> sh);
                unsigned int a1_2 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w1_0_hi : w1_0_tp) >> sh);
                unsigned int a1_3 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w1_1_hi : w1_1_tp) >> sh);

                unsigned int w3_0_lo = __shfl_sync(0xffffffffu, p3_0.x, src);
                unsigned int w3_0_md = __shfl_sync(0xffffffffu, p3_0.y, src);
                unsigned int w3_0_hi = __shfl_sync(0xffffffffu, p3_0.z, src);
                unsigned int w3_0_tp = __shfl_sync(0xffffffffu, p3_0.w, src);
                unsigned int w3_1_lo = __shfl_sync(0xffffffffu, p3_1.x, src);
                unsigned int w3_1_md = __shfl_sync(0xffffffffu, p3_1.y, src);
                unsigned int w3_1_hi = __shfl_sync(0xffffffffu, p3_1.z, src);
                unsigned int w3_1_tp = __shfl_sync(0xffffffffu, p3_1.w, src);
                unsigned int a3_0 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w3_0_lo : w3_0_md) >> sh);
                unsigned int a3_1 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w3_1_lo : w3_1_md) >> sh);
                unsigned int a3_2 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w3_0_hi : w3_0_tp) >> sh);
                unsigned int a3_3 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w3_1_hi : w3_1_tp) >> sh);

                unsigned int bshift = sub << 3;
                unsigned int sfa1 = (((t & 1u) ? s1_1_4 : s1_0_4) >> bshift) & 0xffu;
                unsigned int sfa3 = (((t & 1u) ? s3_1_4 : s3_0_4) >> bshift) & 0xffu;

                unsigned int b0 = v0 ? __ldg(reinterpret_cast<const unsigned int*>(x0_ptr + k_off + k4)) : 0u;
                unsigned int b1 = v0 ? __ldg(reinterpret_cast<const unsigned int*>(x0_ptr + k_off + 16u + k4)) : 0u;
                unsigned int sfb0 = (sx0_4 >> bshift) & 0xffu;
                ds_mma_mxf4_fp8_m16n8k32(g0[0], g0[1], g0[2], g0[3], a1_0, a1_1, a1_2, a1_3, b0, b1, sfa1, sfb0);
                ds_mma_mxf4_fp8_m16n8k32(u0[0], u0[1], u0[2], u0[3], a3_0, a3_1, a3_2, a3_3, b0, b1, sfa3, sfb0);

                if (has_n1) {
                    unsigned int nb0 = v1 ? __ldg(reinterpret_cast<const unsigned int*>(x1_ptr + k_off + k4)) : 0u;
                    unsigned int nb1 = v1 ? __ldg(reinterpret_cast<const unsigned int*>(x1_ptr + k_off + 16u + k4)) : 0u;
                    unsigned int sfb1 = (sx1_4 >> bshift) & 0xffu;
                    ds_mma_mxf4_fp8_m16n8k32(g1[0], g1[1], g1[2], g1[3], a1_0, a1_1, a1_2, a1_3, nb0, nb1, sfa1, sfb1);
                    ds_mma_mxf4_fp8_m16n8k32(u1[0], u1[1], u1[2], u1[3], a3_0, a3_1, a3_2, a3_3, nb0, nb1, sfa3, sfb1);
                }
                if (has_n2) {
                    unsigned int nb0 = v2 ? __ldg(reinterpret_cast<const unsigned int*>(x2_ptr + k_off + k4)) : 0u;
                    unsigned int nb1 = v2 ? __ldg(reinterpret_cast<const unsigned int*>(x2_ptr + k_off + 16u + k4)) : 0u;
                    unsigned int sfb2 = (sx2_4 >> bshift) & 0xffu;
                    ds_mma_mxf4_fp8_m16n8k32(g2[0], g2[1], g2[2], g2[3], a1_0, a1_1, a1_2, a1_3, nb0, nb1, sfa1, sfb2);
                    ds_mma_mxf4_fp8_m16n8k32(u2[0], u2[1], u2[2], u2[3], a3_0, a3_1, a3_2, a3_3, nb0, nb1, sfa3, sfb2);
                }
            }
        }

        auto write_pair = [&](unsigned int base_c, const float gv[4], const float uv[4]) {
            unsigned int c0 = base_c + (t << 1);
            unsigned int c1 = c0 + 1u;
            if (c0 < n_tok) {
                unsigned int packed = grp_slots[start + toff + c0];
                unsigned int flat = (packed >> 8) * top_k + (packed & 0xffu);
                float rw = __ldg(&chosen_weights[flat]);
                if (has0) moe_act[(size_t)flat * inter + r0] = ds_swiglu_capped(gv[0], uv[0], swiglu_limit) * rw;
                if (has1) moe_act[(size_t)flat * inter + r1] = ds_swiglu_capped(gv[2], uv[2], swiglu_limit) * rw;
            }
            if (c1 < n_tok) {
                unsigned int packed = grp_slots[start + toff + c1];
                unsigned int flat = (packed >> 8) * top_k + (packed & 0xffu);
                float rw = __ldg(&chosen_weights[flat]);
                if (has0) moe_act[(size_t)flat * inter + r0] = ds_swiglu_capped(gv[1], uv[1], swiglu_limit) * rw;
                if (has1) moe_act[(size_t)flat * inter + r1] = ds_swiglu_capped(gv[3], uv[3], swiglu_limit) * rw;
            }
        };
        write_pair(0u, g0, u0);
        if (has_n1) write_pair(8u, g1, u1);
        if (has_n2) write_pair(16u, g2, u2);
    }
}

// Native `sm_121a` hardware block-scaled MXFP4 x FP8 Tensor Core grouped down-projection.
// Processes up to 32 tokens per expert weight stream (`4` n=8 tiles in registers) with coalesced
// 128-bit `uint4` K=128 weight loads (`inter` divisible by 128).
// Grid: `(ceil(hidden / 64), max_groups, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_mxfp4_fp8_tc_down_grouped(
    const unsigned char* const* __restrict__ w2_codes_ptrs,
    const unsigned char* const* __restrict__ w2_scales_ptrs,
    const unsigned char* __restrict__ act_e4m3,
    const unsigned char* __restrict__ act_scales,
    const unsigned int* __restrict__ grp_expert,
    const unsigned int* __restrict__ grp_start,
    const unsigned int* __restrict__ grp_count,
    const unsigned int* __restrict__ grp_slots,
    const unsigned int* __restrict__ num_groups_ptr,
    float* __restrict__ moe_partials,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k
) {
    unsigned int grp = blockIdx.y;
    if (grp >= *num_groups_ptr) return;
    unsigned int cnt = grp_count[grp];
    unsigned int start = grp_start[grp];
    unsigned int local_e = grp_expert[grp];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;
    unsigned int grp_base = lane & ~3u;
    unsigned int k4 = t << 2;

    unsigned int row_base = blockIdx.x * 64u + warp * 16u;
    if (row_base >= hidden) return;
    unsigned int r0 = row_base + g;
    unsigned int r1 = r0 + 8u;
    bool has0 = r0 < hidden;
    bool has1 = r1 < hidden;

    unsigned int half_i = inter >> 1;
    unsigned int sb = inter >> 5;
    const unsigned char* w2c = w2_codes_ptrs[local_e];
    const unsigned char* w2s = w2_scales_ptrs[local_e];
    const uint4* w2c0 = has0 ? reinterpret_cast<const uint4*>(w2c + (size_t)r0 * half_i) : nullptr;
    const uint4* w2c1 = has1 ? reinterpret_cast<const uint4*>(w2c + (size_t)r1 * half_i) : nullptr;
    const unsigned int* w2s0 = has0 ? reinterpret_cast<const unsigned int*>(w2s + (size_t)r0 * sb) : nullptr;
    const unsigned int* w2s1 = has1 ? reinterpret_cast<const unsigned int*>(w2s + (size_t)r1 * sb) : nullptr;

    for (unsigned int toff = 0u; toff < cnt; toff += 32u) {
        unsigned int n_tok = (cnt - toff < 32u) ? (cnt - toff) : 32u;
        bool has_n[4] = { true, n_tok > 8u, n_tok > 16u, n_tok > 24u };
        const unsigned char* xp[4];
        const unsigned int* xsp[4];
        bool vp[4];
        #pragma unroll
        for (unsigned int n = 0u; n < 4u; ++n) {
            vp[n] = has_n[n] && (n * 8u + g < n_tok);
            if (vp[n]) {
                unsigned int packed = grp_slots[start + toff + n * 8u + g];
                unsigned int flat = (packed >> 8) * top_k + (packed & 0xffu);
                xp[n] = act_e4m3 + (size_t)flat * inter;
                xsp[n] = reinterpret_cast<const unsigned int*>(act_scales + (size_t)flat * sb);
            } else {
                xp[n] = nullptr;
                xsp[n] = nullptr;
            }
        }

        float acc[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

        for (unsigned int kb4 = 0u; kb4 < (sb >> 2); ++kb4) {
            unsigned int kb_base = kb4 << 2;
            uint4 p0 = has0 ? __ldg(&w2c0[kb_base + t]) : make_uint4(0u, 0u, 0u, 0u);
            uint4 p1 = has1 ? __ldg(&w2c1[kb_base + t]) : make_uint4(0u, 0u, 0u, 0u);
            unsigned int s0_4 = has0 ? __ldg(&w2s0[kb4]) : 0x7f7f7f7fu;
            unsigned int s1_4 = has1 ? __ldg(&w2s1[kb4]) : 0x7f7f7f7fu;
            unsigned int sx4[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) sx4[n] = vp[n] ? __ldg(&xsp[n][kb4]) : 0x7f7f7f7fu;

            #pragma unroll
            for (unsigned int sub = 0u; sub < 4u; ++sub) {
                unsigned int src = grp_base + sub;
                unsigned int kb = kb_base + sub;
                unsigned int k_off = kb << 5;
                unsigned int sh = (t & 1u) << 4;

                unsigned int w0_lo = __shfl_sync(0xffffffffu, p0.x, src);
                unsigned int w0_md = __shfl_sync(0xffffffffu, p0.y, src);
                unsigned int w0_hi = __shfl_sync(0xffffffffu, p0.z, src);
                unsigned int w0_tp = __shfl_sync(0xffffffffu, p0.w, src);
                unsigned int w1_lo = __shfl_sync(0xffffffffu, p1.x, src);
                unsigned int w1_md = __shfl_sync(0xffffffffu, p1.y, src);
                unsigned int w1_hi = __shfl_sync(0xffffffffu, p1.z, src);
                unsigned int w1_tp = __shfl_sync(0xffffffffu, p1.w, src);
                unsigned int a0 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w0_lo : w0_md) >> sh);
                unsigned int a1 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w1_lo : w1_md) >> sh);
                unsigned int a2 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w0_hi : w0_tp) >> sh);
                unsigned int a3 = ds_unpack4_e2m1_mxf8f6f4(((t < 2u) ? w1_hi : w1_tp) >> sh);

                unsigned int bshift = sub << 3;
                unsigned int sfa = (((t & 1u) ? s1_4 : s0_4) >> bshift) & 0xffu;

                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    if (!has_n[n]) continue;
                    unsigned int b0 = vp[n] ? __ldg(reinterpret_cast<const unsigned int*>(xp[n] + k_off + k4)) : 0u;
                    unsigned int b1 = vp[n] ? __ldg(reinterpret_cast<const unsigned int*>(xp[n] + k_off + 16u + k4)) : 0u;
                    unsigned int sfb = (sx4[n] >> bshift) & 0xffu;
                    ds_mma_mxf4_fp8_m16n8k32(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        }

        #pragma unroll
        for (unsigned int n = 0u; n < 4u; ++n) {
            if (!has_n[n]) continue;
            unsigned int c0 = n * 8u + (t << 1);
            unsigned int c1 = c0 + 1u;
            if (c0 < n_tok) {
                unsigned int packed = grp_slots[start + toff + c0];
                unsigned int flat = (packed >> 8) * top_k + (packed & 0xffu);
                if (has0) moe_partials[(size_t)flat * hidden + r0] = acc[n][0];
                if (has1) moe_partials[(size_t)flat * hidden + r1] = acc[n][2];
            }
            if (c1 < n_tok) {
                unsigned int packed = grp_slots[start + toff + c1];
                unsigned int flat = (packed >> 8) * top_k + (packed & 0xffu);
                if (has0) moe_partials[(size_t)flat * hidden + r0] = acc[n][1];
                if (has1) moe_partials[(size_t)flat * hidden + r1] = acc[n][3];
            }
        }
    }
}

// Wave 8 coalesced `B<=8` SMEM-staged hardware `mxf8f6f4` MXFP4 x FP8 TC routed MoE gate+up+SwiGLU
// with fused 32-element UE8M0 FP8 E4M3 quantization (eliminates `moe_act` FP32 traffic and `act_quant_fp8_pack_routed`).
// 4 warps per CTA own 64 rows (16 rows/warp, 2 UE8M0 blocks/CTA), streaming full 128B cachelines (K=256) sequentially.
// Requires `batch <= 8` (`grp_count <= 8`), `hidden % 256 == 0`, and `inter % 64 == 0`.
// Grid: `(inter / 64, max_groups, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 4) void ds_mxfp4_fp8_tc_gate_up_silu_pack_b8(
    const unsigned char* const* __restrict__ w1_codes_ptrs,
    const unsigned char* const* __restrict__ w1_scales_ptrs,
    const unsigned char* const* __restrict__ w3_codes_ptrs,
    const unsigned char* const* __restrict__ w3_scales_ptrs,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    const float* __restrict__ chosen_weights,
    const unsigned int* __restrict__ grp_expert,
    const unsigned int* __restrict__ grp_start,
    const unsigned int* __restrict__ grp_count,
    const unsigned int* __restrict__ grp_slots,
    const unsigned int* __restrict__ num_groups_ptr,
    unsigned char* __restrict__ out_e4m3,
    unsigned char* __restrict__ out_scales,
    unsigned int inter,
    unsigned int hidden,
    unsigned int top_k,
    float swiglu_limit
) {
    unsigned int grp = blockIdx.y;
    if (grp >= *num_groups_ptr) return;
    unsigned int cnt = grp_count[grp];
    unsigned int start = grp_start[grp];
    unsigned int local_e = grp_expert[grp];
    unsigned int n_base = blockIdx.x * 64u;
    if (n_base >= inter) return;

    __shared__ __align__(16) unsigned char smW[4][16][144];
    __shared__ unsigned char smWS[4][16][8];
    __shared__ float smVal[2][32][8];
    __shared__ unsigned int smTok[8];
    __shared__ unsigned int smFlat[8];
    __shared__ float smWt[8];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t_col = lane & 3u;
    unsigned int k_off = t_col << 3;
    unsigned int lrow0 = lane >> 3;
    unsigned int lc16 = (lane & 7u) << 4;

    if (tid < 8u) {
        if (tid < cnt) {
            unsigned int pk = grp_slots[start + tid];
            unsigned int tok = pk >> 8;
            unsigned int flat = tok * top_k + (pk & 0xffu);
            smTok[tid] = tok;
            smFlat[tid] = flat;
            smWt[tid] = __ldg(&chosen_weights[flat]);
        } else {
            smTok[tid] = 0xffffffffu;
            smFlat[tid] = 0u;
            smWt[tid] = 0.0f;
        }
    }
    __syncthreads();

    unsigned int row_base = n_base + warp * 16u;
    unsigned int half_h = hidden >> 1;
    unsigned int sb = hidden >> 5;
    unsigned int n_k256 = hidden >> 8;
    const unsigned char* w1c = w1_codes_ptrs[local_e];
    const unsigned char* w1s = w1_scales_ptrs[local_e];
    const unsigned char* w3c = w3_codes_ptrs[local_e];
    const unsigned char* w3s = w3_scales_ptrs[local_e];

    bool v0 = g < cnt;
    unsigned int tok_g = v0 ? smTok[g] : 0u;
    const unsigned char* x_ptr = v0 ? (x_e4m3 + (size_t)tok_g * hidden) : nullptr;
    const float4* xs_ptr = v0 ? reinterpret_cast<const float4*>(x_scales + (size_t)tok_g * sb) : nullptr;

    float g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto stage_load = [&](const unsigned char* wc, const unsigned char* ws, unsigned int kh, unsigned int ks, uint4 wv[4], uint2& sv) {
        #pragma unroll
        for (unsigned int it = 0u; it < 4u; ++it) {
            unsigned int r = lrow0 + it * 4u;
            wv[it] = __ldg(reinterpret_cast<const uint4*>(wc + (size_t)(row_base + r) * half_h + kh + lc16));
        }
        if (lane < 16u) {
            sv = __ldg(reinterpret_cast<const uint2*>(ws + (size_t)(row_base + lane) * sb + ks));
        }
    };
    auto stage_store = [&](const uint4 wv[4], uint2 sv) {
        #pragma unroll
        for (unsigned int it = 0u; it < 4u; ++it) {
            unsigned int r = lrow0 + it * 4u;
            *reinterpret_cast<uint4*>(&smW[warp][r][lc16]) = wv[it];
        }
        if (lane < 16u) {
            *reinterpret_cast<uint2*>(&smWS[warp][lane][0]) = sv;
        }
        __syncwarp();
    };
    auto mma_8 = [&](float acc[4], const uint2 xv[8], unsigned int sx_lo, unsigned int sx_hi) {
        #pragma unroll
        for (unsigned int kb = 0u; kb < 8u; ++kb) {
            unsigned int kh_off = (kb << 4) + (t_col << 2);
            unsigned int wr0 = *reinterpret_cast<const unsigned int*>(&smW[warp][g][kh_off]);
            unsigned int wr1 = *reinterpret_cast<const unsigned int*>(&smW[warp][g + 8u][kh_off]);
            unsigned int a0 = ds_unpack4_e2m1_mxf8f6f4(wr0 & 0xffffu);
            unsigned int a1 = ds_unpack4_e2m1_mxf8f6f4(wr1 & 0xffffu);
            unsigned int a2 = ds_unpack4_e2m1_mxf8f6f4(wr0 >> 16);
            unsigned int a3 = ds_unpack4_e2m1_mxf8f6f4(wr1 >> 16);
            unsigned int sfa = (t_col & 1u) ? (unsigned int)smWS[warp][g + 8u][kb] : (unsigned int)smWS[warp][g][kb];
            unsigned int sfb = (((kb < 4u) ? sx_lo : sx_hi) >> ((kb & 3u) << 3)) & 0xffu;
            ds_mma_mxf4_fp8_m16n8k32(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, xv[kb].x, xv[kb].y, sfa, sfb);
        }
        __syncwarp();
    };

    uint4 cur_w[4], nxt_w[4];
    uint2 cur_s = make_uint2(0u, 0u), nxt_s = make_uint2(0u, 0u);
    stage_load(w1c, w1s, 0u, 0u, cur_w, cur_s);

    for (unsigned int k256 = 0u; k256 < n_k256; ++k256) {
        unsigned int k = k256 << 8;
        unsigned int kh = k256 << 7;
        unsigned int ks = k256 << 3;

        unsigned int sx_lo = v0 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs_ptr[k256 * 2u])) : 0x7f7f7f7fu;
        unsigned int sx_hi = v0 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs_ptr[k256 * 2u + 1u])) : 0x7f7f7f7fu;
        uint2 xv[8];
        #pragma unroll
        for (unsigned int kb = 0u; kb < 8u; ++kb) {
            xv[kb] = v0 ? __ldg(reinterpret_cast<const uint2*>(x_ptr + k + (kb << 5) + k_off)) : make_uint2(0u, 0u);
        }

        // Store W1(k256) to SMEM, prefetch W3(k256) to regs while computing W1 MMAs.
        stage_store(cur_w, cur_s);
        stage_load(w3c, w3s, kh, ks, nxt_w, nxt_s);
        mma_8(g0, xv, sx_lo, sx_hi);

        // Store W3(k256) to SMEM, prefetch W1(k256+1) to regs while computing W3 MMAs.
        stage_store(nxt_w, nxt_s);
        if (k256 + 1u < n_k256) {
            stage_load(w1c, w1s, (k256 + 1u) << 7, (k256 + 1u) << 3, cur_w, cur_s);
        }
        mma_8(u0, xv, sx_lo, sx_hi);
    }

    unsigned int blk32 = warp >> 1;
    unsigned int r_in32 = (warp & 1u) * 16u + g;
    unsigned int c0 = t_col << 1;
    unsigned int c1 = c0 + 1u;
    if (c0 < cnt) {
        float wt0 = smWt[c0];
        smVal[blk32][r_in32][c0] = ds_swiglu_capped(g0[0], u0[0], swiglu_limit) * wt0;
        smVal[blk32][r_in32 + 8u][c0] = ds_swiglu_capped(g0[2], u0[2], swiglu_limit) * wt0;
    }
    if (c1 < cnt) {
        float wt1 = smWt[c1];
        smVal[blk32][r_in32][c1] = ds_swiglu_capped(g0[1], u0[1], swiglu_limit) * wt1;
        smVal[blk32][r_in32 + 8u][c1] = ds_swiglu_capped(g0[3], u0[3], swiglu_limit) * wt1;
    }
    __syncthreads();

    // Fused 32-element UE8M0 FP8 E4M3 quantization: warps 0..1 handle blk32=0, warps 2..3 handle blk32=1.
    unsigned int sb_cols = inter >> 5;
    unsigned int sb_idx = (n_base >> 5) + blk32;
    unsigned int col_base = n_base + blk32 * 32u;
    for (unsigned int c = (warp & 1u); c < cnt; c += 2u) {
        float val = smVal[blk32][lane][c];
        float amax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        float sc = ds_ue8m0_ceil_f32(fmaxf(amax, 1e-4f) / 448.0f);
        size_t flat = smFlat[c];
        out_e4m3[flat * inter + col_base + lane] = ds_f32_to_e4m3_u8(val / sc);
        if (lane == 0u) {
            out_scales[flat * sb_cols + sb_idx] = ds_f32_pow2_to_ue8m0(sc);
        }
    }
}

// Wave 8 coalesced `B<=8` SMEM-staged hardware `mxf8f6f4` MXFP4 x FP8 TC routed MoE down-projection.
// 4 warps per CTA own 64 output rows (16 rows/warp), streaming full 128B cachelines (K=256) sequentially with zero K-split.
// Requires `batch <= 8` (`grp_count <= 8`), `inter % 256 == 0`, and `hidden % 64 == 0`.
// Grid: `(hidden / 64, max_groups, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 4) void ds_mxfp4_fp8_tc_down_b8(
    const unsigned char* const* __restrict__ w2_codes_ptrs,
    const unsigned char* const* __restrict__ w2_scales_ptrs,
    const unsigned char* __restrict__ act_e4m3,
    const unsigned char* __restrict__ act_scales,
    const unsigned int* __restrict__ grp_expert,
    const unsigned int* __restrict__ grp_start,
    const unsigned int* __restrict__ grp_count,
    const unsigned int* __restrict__ grp_slots,
    const unsigned int* __restrict__ num_groups_ptr,
    float* __restrict__ moe_partials,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k
) {
    unsigned int grp = blockIdx.y;
    if (grp >= *num_groups_ptr) return;
    unsigned int cnt = grp_count[grp];
    unsigned int start = grp_start[grp];
    unsigned int local_e = grp_expert[grp];
    unsigned int n_base = blockIdx.x * 64u;
    if (n_base >= hidden) return;

    __shared__ __align__(16) unsigned char smW[4][16][144];
    __shared__ unsigned char smWS[4][16][8];
    __shared__ unsigned int smFlat[8];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t_col = lane & 3u;
    unsigned int k_off = t_col << 3;
    unsigned int lrow0 = lane >> 3;
    unsigned int lc16 = (lane & 7u) << 4;

    if (tid < 8u) {
        if (tid < cnt) {
            unsigned int pk = grp_slots[start + tid];
            smFlat[tid] = (pk >> 8) * top_k + (pk & 0xffu);
        } else {
            smFlat[tid] = 0xffffffffu;
        }
    }
    __syncthreads();

    unsigned int row_base = n_base + warp * 16u;
    unsigned int half_i = inter >> 1;
    unsigned int sb = inter >> 5;
    unsigned int n_k256 = inter >> 8;
    const unsigned char* w2c = w2_codes_ptrs[local_e];
    const unsigned char* w2s = w2_scales_ptrs[local_e];

    bool v0 = g < cnt;
    size_t flat_g = v0 ? smFlat[g] : 0u;
    const unsigned char* x_ptr = v0 ? (act_e4m3 + flat_g * inter) : nullptr;
    const uint2* xs_ptr = v0 ? reinterpret_cast<const uint2*>(act_scales + flat_g * sb) : nullptr;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 cur_w[4];
    uint2 cur_s = make_uint2(0u, 0u);
    auto load_tile = [&](unsigned int k256, uint4 wv[4], uint2& sv) {
        unsigned int kh = k256 << 7;
        unsigned int ks = k256 << 3;
        #pragma unroll
        for (unsigned int it = 0u; it < 4u; ++it) {
            unsigned int r = lrow0 + it * 4u;
            wv[it] = __ldg(reinterpret_cast<const uint4*>(w2c + (size_t)(row_base + r) * half_i + kh + lc16));
        }
        if (lane < 16u) {
            sv = __ldg(reinterpret_cast<const uint2*>(w2s + (size_t)(row_base + lane) * sb + ks));
        }
    };
    load_tile(0u, cur_w, cur_s);

    for (unsigned int k256 = 0u; k256 < n_k256; ++k256) {
        unsigned int k = k256 << 8;
        #pragma unroll
        for (unsigned int it = 0u; it < 4u; ++it) {
            unsigned int r = lrow0 + it * 4u;
            *reinterpret_cast<uint4*>(&smW[warp][r][lc16]) = cur_w[it];
        }
        if (lane < 16u) {
            *reinterpret_cast<uint2*>(&smWS[warp][lane][0]) = cur_s;
        }
        uint2 sx8 = v0 ? __ldg(&xs_ptr[k256]) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
        __syncwarp();

        if (k256 + 1u < n_k256) {
            load_tile(k256 + 1u, cur_w, cur_s);
        }

        #pragma unroll
        for (unsigned int kb = 0u; kb < 8u; ++kb) {
            unsigned int kh_off = (kb << 4) + (t_col << 2);
            unsigned int wr0 = *reinterpret_cast<const unsigned int*>(&smW[warp][g][kh_off]);
            unsigned int wr1 = *reinterpret_cast<const unsigned int*>(&smW[warp][g + 8u][kh_off]);
            unsigned int a0 = ds_unpack4_e2m1_mxf8f6f4(wr0 & 0xffffu);
            unsigned int a1 = ds_unpack4_e2m1_mxf8f6f4(wr1 & 0xffffu);
            unsigned int a2 = ds_unpack4_e2m1_mxf8f6f4(wr0 >> 16);
            unsigned int a3 = ds_unpack4_e2m1_mxf8f6f4(wr1 >> 16);
            unsigned int sfa = (t_col & 1u) ? (unsigned int)smWS[warp][g + 8u][kb] : (unsigned int)smWS[warp][g][kb];
            uint2 xv = v0 ? __ldg(reinterpret_cast<const uint2*>(x_ptr + k + (kb << 5) + k_off)) : make_uint2(0u, 0u);
            unsigned int sfb = (((kb < 4u) ? sx8.x : sx8.y) >> ((kb & 3u) << 3)) & 0xffu;
            ds_mma_mxf4_fp8_m16n8k32(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, xv.x, xv.y, sfa, sfb);
        }
        __syncwarp();
    }

    unsigned int c0 = t_col << 1;
    unsigned int c1 = c0 + 1u;
    if (c0 < cnt) {
        size_t flat0 = smFlat[c0];
        moe_partials[flat0 * hidden + row_base + g] = acc[0];
        moe_partials[flat0 * hidden + row_base + g + 8u] = acc[2];
    }
    if (c1 < cnt) {
        size_t flat1 = smFlat[c1];
        moe_partials[flat1 * hidden + row_base + g] = acc[1];
        moe_partials[flat1 * hidden + row_base + g + 8u] = acc[3];
    }
}

// Coalesced `B<=16` SMEM-staged hardware `mxf8f6f4` MXFP4 x FP8 TC routed MoE gate+up+SwiGLU+FP8-pack.
// Streams each expert weight tile (K=256, 128B full cachelines) once across up to 16 tokens in a group,
// skipping the second 8-token MMA tile whenever `cnt <= 8`.
// Requires `batch <= 16` (`grp_count <= 16`), `hidden % 256 == 0`, and `inter % 256 == 0`.
// Grid: `(inter / 64, max_groups, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 4) void ds_mxfp4_fp8_tc_gate_up_silu_pack_b16(
    const unsigned char* const* __restrict__ w1_codes_ptrs,
    const unsigned char* const* __restrict__ w1_scales_ptrs,
    const unsigned char* const* __restrict__ w3_codes_ptrs,
    const unsigned char* const* __restrict__ w3_scales_ptrs,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    const float* __restrict__ chosen_weights,
    const unsigned int* __restrict__ grp_expert,
    const unsigned int* __restrict__ grp_start,
    const unsigned int* __restrict__ grp_count,
    const unsigned int* __restrict__ grp_slots,
    const unsigned int* __restrict__ num_groups_ptr,
    unsigned char* __restrict__ out_e4m3,
    unsigned char* __restrict__ out_scales,
    unsigned int inter,
    unsigned int hidden,
    unsigned int top_k,
    float swiglu_limit
) {
    unsigned int grp = blockIdx.y;
    if (grp >= *num_groups_ptr) return;
    unsigned int cnt = grp_count[grp];
    unsigned int start = grp_start[grp];
    unsigned int local_e = grp_expert[grp];
    unsigned int n_base = blockIdx.x * 64u;
    if (n_base >= inter) return;

    __shared__ __align__(16) unsigned char smW[4][16][144];
    __shared__ unsigned char smWS[4][16][8];
    __shared__ float smVal[2][32][16];
    __shared__ unsigned int smTok[16];
    __shared__ unsigned int smFlat[16];
    __shared__ float smWt[16];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t_col = lane & 3u;
    unsigned int k_off = t_col << 3;
    unsigned int lrow0 = lane >> 3;
    unsigned int lc16 = (lane & 7u) << 4;

    if (tid < 16u) {
        if (tid < cnt) {
            unsigned int pk = grp_slots[start + tid];
            unsigned int tok = pk >> 8;
            unsigned int flat = tok * top_k + (pk & 0xffu);
            smTok[tid] = tok;
            smFlat[tid] = flat;
            smWt[tid] = __ldg(&chosen_weights[flat]);
        } else {
            smTok[tid] = 0xffffffffu;
            smFlat[tid] = 0u;
            smWt[tid] = 0.0f;
        }
    }
    __syncthreads();

    unsigned int row_base = n_base + warp * 16u;
    unsigned int half_h = hidden >> 1;
    unsigned int sb = hidden >> 5;
    unsigned int n_k256 = hidden >> 8;
    const unsigned char* w1c = w1_codes_ptrs[local_e];
    const unsigned char* w1s = w1_scales_ptrs[local_e];
    const unsigned char* w3c = w3_codes_ptrs[local_e];
    const unsigned char* w3s = w3_scales_ptrs[local_e];

    bool v0 = g < cnt;
    bool v1 = (g + 8u) < cnt;
    bool has_hi = cnt > 8u;
    unsigned int tok0 = v0 ? smTok[g] : 0u;
    unsigned int tok1 = v1 ? smTok[g + 8u] : 0u;
    const unsigned char* x_ptr0 = v0 ? (x_e4m3 + (size_t)tok0 * hidden) : nullptr;
    const float4* xs_ptr0 = v0 ? reinterpret_cast<const float4*>(x_scales + (size_t)tok0 * sb) : nullptr;
    const unsigned char* x_ptr1 = v1 ? (x_e4m3 + (size_t)tok1 * hidden) : nullptr;
    const float4* xs_ptr1 = v1 ? reinterpret_cast<const float4*>(x_scales + (size_t)tok1 * sb) : nullptr;

    float g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto stage_load = [&](const unsigned char* wc, const unsigned char* ws, unsigned int kh, unsigned int ks, uint4 wv[4], uint2& sv) {
        #pragma unroll
        for (unsigned int it = 0u; it < 4u; ++it) {
            unsigned int r = lrow0 + it * 4u;
            wv[it] = __ldg(reinterpret_cast<const uint4*>(wc + (size_t)(row_base + r) * half_h + kh + lc16));
        }
        if (lane < 16u) {
            sv = __ldg(reinterpret_cast<const uint2*>(ws + (size_t)(row_base + lane) * sb + ks));
        }
    };
    auto stage_store = [&](const uint4 wv[4], uint2 sv) {
        #pragma unroll
        for (unsigned int it = 0u; it < 4u; ++it) {
            unsigned int r = lrow0 + it * 4u;
            *reinterpret_cast<uint4*>(&smW[warp][r][lc16]) = wv[it];
        }
        if (lane < 16u) {
            *reinterpret_cast<uint2*>(&smWS[warp][lane][0]) = sv;
        }
        __syncwarp();
    };
    auto mma_8 = [&](float acc0[4], float acc1[4],
                     const uint2 xv0[8], unsigned int sx0_lo, unsigned int sx0_hi,
                     const uint2 xv1[8], unsigned int sx1_lo, unsigned int sx1_hi) {
        #pragma unroll
        for (unsigned int kb = 0u; kb < 8u; ++kb) {
            unsigned int kh_off = (kb << 4) + (t_col << 2);
            unsigned int wr0 = *reinterpret_cast<const unsigned int*>(&smW[warp][g][kh_off]);
            unsigned int wr1 = *reinterpret_cast<const unsigned int*>(&smW[warp][g + 8u][kh_off]);
            unsigned int a0 = ds_unpack4_e2m1_mxf8f6f4(wr0 & 0xffffu);
            unsigned int a1 = ds_unpack4_e2m1_mxf8f6f4(wr1 & 0xffffu);
            unsigned int a2 = ds_unpack4_e2m1_mxf8f6f4(wr0 >> 16);
            unsigned int a3 = ds_unpack4_e2m1_mxf8f6f4(wr1 >> 16);
            unsigned int sfa = (t_col & 1u) ? (unsigned int)smWS[warp][g + 8u][kb] : (unsigned int)smWS[warp][g][kb];
            unsigned int sfb0 = (((kb < 4u) ? sx0_lo : sx0_hi) >> ((kb & 3u) << 3)) & 0xffu;
            ds_mma_mxf4_fp8_m16n8k32(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, xv0[kb].x, xv0[kb].y, sfa, sfb0);
            if (has_hi) {
                unsigned int sfb1 = (((kb < 4u) ? sx1_lo : sx1_hi) >> ((kb & 3u) << 3)) & 0xffu;
                ds_mma_mxf4_fp8_m16n8k32(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, xv1[kb].x, xv1[kb].y, sfa, sfb1);
            }
        }
        __syncwarp();
    };

    uint4 cur_w[4], nxt_w[4];
    uint2 cur_s = make_uint2(0u, 0u), nxt_s = make_uint2(0u, 0u);
    stage_load(w1c, w1s, 0u, 0u, cur_w, cur_s);

    for (unsigned int k256 = 0u; k256 < n_k256; ++k256) {
        unsigned int k = k256 << 8;
        unsigned int kh = k256 << 7;
        unsigned int ks = k256 << 3;

        unsigned int sx0_lo = v0 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs_ptr0[k256 * 2u])) : 0x7f7f7f7fu;
        unsigned int sx0_hi = v0 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs_ptr0[k256 * 2u + 1u])) : 0x7f7f7f7fu;
        uint2 xv0[8];
        #pragma unroll
        for (unsigned int kb = 0u; kb < 8u; ++kb) {
            xv0[kb] = v0 ? __ldg(reinterpret_cast<const uint2*>(x_ptr0 + k + (kb << 5) + k_off)) : make_uint2(0u, 0u);
        }
        unsigned int sx1_lo = 0x7f7f7f7fu, sx1_hi = 0x7f7f7f7fu;
        uint2 xv1[8];
        if (has_hi) {
            sx1_lo = v1 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs_ptr1[k256 * 2u])) : 0x7f7f7f7fu;
            sx1_hi = v1 ? ds_pack4_f32_scales_to_ue8m0(__ldg(&xs_ptr1[k256 * 2u + 1u])) : 0x7f7f7f7fu;
            #pragma unroll
            for (unsigned int kb = 0u; kb < 8u; ++kb) {
                xv1[kb] = v1 ? __ldg(reinterpret_cast<const uint2*>(x_ptr1 + k + (kb << 5) + k_off)) : make_uint2(0u, 0u);
            }
        }

        stage_store(cur_w, cur_s);
        stage_load(w3c, w3s, kh, ks, nxt_w, nxt_s);
        mma_8(g0, g1, xv0, sx0_lo, sx0_hi, xv1, sx1_lo, sx1_hi);

        stage_store(nxt_w, nxt_s);
        if (k256 + 1u < n_k256) {
            stage_load(w1c, w1s, (k256 + 1u) << 7, (k256 + 1u) << 3, cur_w, cur_s);
        }
        mma_8(u0, u1, xv0, sx0_lo, sx0_hi, xv1, sx1_lo, sx1_hi);
    }

    unsigned int blk32 = warp >> 1;
    unsigned int r_in32 = (warp & 1u) * 16u + g;
    unsigned int c0 = t_col << 1;
    unsigned int c1 = c0 + 1u;
    if (c0 < cnt) {
        float wt0 = smWt[c0];
        smVal[blk32][r_in32][c0] = ds_swiglu_capped(g0[0], u0[0], swiglu_limit) * wt0;
        smVal[blk32][r_in32 + 8u][c0] = ds_swiglu_capped(g0[2], u0[2], swiglu_limit) * wt0;
    }
    if (c1 < cnt) {
        float wt1 = smWt[c1];
        smVal[blk32][r_in32][c1] = ds_swiglu_capped(g0[1], u0[1], swiglu_limit) * wt1;
        smVal[blk32][r_in32 + 8u][c1] = ds_swiglu_capped(g0[3], u0[3], swiglu_limit) * wt1;
    }
    if (has_hi) {
        unsigned int c0_hi = c0 + 8u;
        unsigned int c1_hi = c1 + 8u;
        if (c0_hi < cnt) {
            float wt0 = smWt[c0_hi];
            smVal[blk32][r_in32][c0_hi] = ds_swiglu_capped(g1[0], u1[0], swiglu_limit) * wt0;
            smVal[blk32][r_in32 + 8u][c0_hi] = ds_swiglu_capped(g1[2], u1[2], swiglu_limit) * wt0;
        }
        if (c1_hi < cnt) {
            float wt1 = smWt[c1_hi];
            smVal[blk32][r_in32][c1_hi] = ds_swiglu_capped(g1[1], u1[1], swiglu_limit) * wt1;
            smVal[blk32][r_in32 + 8u][c1_hi] = ds_swiglu_capped(g1[3], u1[3], swiglu_limit) * wt1;
        }
    }
    __syncthreads();

    unsigned int sb_cols = inter >> 5;
    unsigned int sb_idx = (n_base >> 5) + blk32;
    unsigned int col_base = n_base + blk32 * 32u;
    for (unsigned int c = (warp & 1u); c < cnt; c += 2u) {
        float val = smVal[blk32][lane][c];
        float amax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        float sc = ds_ue8m0_ceil_f32(fmaxf(amax, 1e-4f) / 448.0f);
        size_t flat = smFlat[c];
        out_e4m3[flat * inter + col_base + lane] = ds_f32_to_e4m3_u8(val / sc);
        if (lane == 0u) {
            out_scales[flat * sb_cols + sb_idx] = ds_f32_pow2_to_ue8m0(sc);
        }
    }
}

// Coalesced `B<=16` SMEM-staged hardware `mxf8f6f4` MXFP4 x FP8 TC routed MoE down-projection.
// Streams each expert weight tile (K=256, 128B full cachelines) once across up to 16 tokens in a group.
// Requires `batch <= 16` (`grp_count <= 16`), `inter % 256 == 0`, and `hidden % 64 == 0`.
// Grid: `(hidden / 64, max_groups, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 4) void ds_mxfp4_fp8_tc_down_b16(
    const unsigned char* const* __restrict__ w2_codes_ptrs,
    const unsigned char* const* __restrict__ w2_scales_ptrs,
    const unsigned char* __restrict__ act_e4m3,
    const unsigned char* __restrict__ act_scales,
    const unsigned int* __restrict__ grp_expert,
    const unsigned int* __restrict__ grp_start,
    const unsigned int* __restrict__ grp_count,
    const unsigned int* __restrict__ grp_slots,
    const unsigned int* __restrict__ num_groups_ptr,
    float* __restrict__ moe_partials,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k
) {
    unsigned int grp = blockIdx.y;
    if (grp >= *num_groups_ptr) return;
    unsigned int cnt = grp_count[grp];
    unsigned int start = grp_start[grp];
    unsigned int local_e = grp_expert[grp];
    unsigned int n_base = blockIdx.x * 64u;
    if (n_base >= hidden) return;

    __shared__ __align__(16) unsigned char smW[4][16][144];
    __shared__ unsigned char smWS[4][16][8];
    __shared__ unsigned int smFlat[16];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t_col = lane & 3u;
    unsigned int k_off = t_col << 3;
    unsigned int lrow0 = lane >> 3;
    unsigned int lc16 = (lane & 7u) << 4;

    if (tid < 16u) {
        if (tid < cnt) {
            unsigned int pk = grp_slots[start + tid];
            smFlat[tid] = (pk >> 8) * top_k + (pk & 0xffu);
        } else {
            smFlat[tid] = 0xffffffffu;
        }
    }
    __syncthreads();

    unsigned int row_base = n_base + warp * 16u;
    unsigned int half_i = inter >> 1;
    unsigned int sb = inter >> 5;
    unsigned int n_k256 = inter >> 8;
    const unsigned char* w2c = w2_codes_ptrs[local_e];
    const unsigned char* w2s = w2_scales_ptrs[local_e];

    bool v0 = g < cnt;
    bool v1 = (g + 8u) < cnt;
    bool has_hi = cnt > 8u;
    size_t flat0 = v0 ? smFlat[g] : 0u;
    size_t flat1 = v1 ? smFlat[g + 8u] : 0u;
    const unsigned char* x_ptr0 = v0 ? (act_e4m3 + flat0 * inter) : nullptr;
    const uint2* xs_ptr0 = v0 ? reinterpret_cast<const uint2*>(act_scales + flat0 * sb) : nullptr;
    const unsigned char* x_ptr1 = v1 ? (act_e4m3 + flat1 * inter) : nullptr;
    const uint2* xs_ptr1 = v1 ? reinterpret_cast<const uint2*>(act_scales + flat1 * sb) : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 cur_w[4];
    uint2 cur_s = make_uint2(0u, 0u);
    auto load_tile = [&](unsigned int k256, uint4 wv[4], uint2& sv) {
        unsigned int kh = k256 << 7;
        unsigned int ks = k256 << 3;
        #pragma unroll
        for (unsigned int it = 0u; it < 4u; ++it) {
            unsigned int r = lrow0 + it * 4u;
            wv[it] = __ldg(reinterpret_cast<const uint4*>(w2c + (size_t)(row_base + r) * half_i + kh + lc16));
        }
        if (lane < 16u) {
            sv = __ldg(reinterpret_cast<const uint2*>(w2s + (size_t)(row_base + lane) * sb + ks));
        }
    };
    load_tile(0u, cur_w, cur_s);

    for (unsigned int k256 = 0u; k256 < n_k256; ++k256) {
        unsigned int k = k256 << 8;
        #pragma unroll
        for (unsigned int it = 0u; it < 4u; ++it) {
            unsigned int r = lrow0 + it * 4u;
            *reinterpret_cast<uint4*>(&smW[warp][r][lc16]) = cur_w[it];
        }
        if (lane < 16u) {
            *reinterpret_cast<uint2*>(&smWS[warp][lane][0]) = cur_s;
        }
        uint2 sx8_0 = v0 ? __ldg(&xs_ptr0[k256]) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
        uint2 sx8_1 = (has_hi && v1) ? __ldg(&xs_ptr1[k256]) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
        __syncwarp();

        if (k256 + 1u < n_k256) {
            load_tile(k256 + 1u, cur_w, cur_s);
        }

        #pragma unroll
        for (unsigned int kb = 0u; kb < 8u; ++kb) {
            unsigned int kh_off = (kb << 4) + (t_col << 2);
            unsigned int wr0 = *reinterpret_cast<const unsigned int*>(&smW[warp][g][kh_off]);
            unsigned int wr1 = *reinterpret_cast<const unsigned int*>(&smW[warp][g + 8u][kh_off]);
            unsigned int a0 = ds_unpack4_e2m1_mxf8f6f4(wr0 & 0xffffu);
            unsigned int a1 = ds_unpack4_e2m1_mxf8f6f4(wr1 & 0xffffu);
            unsigned int a2 = ds_unpack4_e2m1_mxf8f6f4(wr0 >> 16);
            unsigned int a3 = ds_unpack4_e2m1_mxf8f6f4(wr1 >> 16);
            unsigned int sfa = (t_col & 1u) ? (unsigned int)smWS[warp][g + 8u][kb] : (unsigned int)smWS[warp][g][kb];
            uint2 xv0 = v0 ? __ldg(reinterpret_cast<const uint2*>(x_ptr0 + k + (kb << 5) + k_off)) : make_uint2(0u, 0u);
            unsigned int sfb0 = (((kb < 4u) ? sx8_0.x : sx8_0.y) >> ((kb & 3u) << 3)) & 0xffu;
            ds_mma_mxf4_fp8_m16n8k32(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, xv0.x, xv0.y, sfa, sfb0);
            if (has_hi) {
                uint2 xv1 = v1 ? __ldg(reinterpret_cast<const uint2*>(x_ptr1 + k + (kb << 5) + k_off)) : make_uint2(0u, 0u);
                unsigned int sfb1 = (((kb < 4u) ? sx8_1.x : sx8_1.y) >> ((kb & 3u) << 3)) & 0xffu;
                ds_mma_mxf4_fp8_m16n8k32(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, xv1.x, xv1.y, sfa, sfb1);
            }
        }
        __syncwarp();
    }

    unsigned int c0 = t_col << 1;
    unsigned int c1 = c0 + 1u;
    if (c0 < cnt) {
        size_t fl = smFlat[c0];
        moe_partials[fl * hidden + row_base + g] = acc0[0];
        moe_partials[fl * hidden + row_base + g + 8u] = acc0[2];
    }
    if (c1 < cnt) {
        size_t fl = smFlat[c1];
        moe_partials[fl * hidden + row_base + g] = acc0[1];
        moe_partials[fl * hidden + row_base + g + 8u] = acc0[3];
    }
    if (has_hi) {
        unsigned int c0_hi = c0 + 8u;
        unsigned int c1_hi = c1 + 8u;
        if (c0_hi < cnt) {
            size_t fl = smFlat[c0_hi];
            moe_partials[fl * hidden + row_base + g] = acc1[0];
            moe_partials[fl * hidden + row_base + g + 8u] = acc1[2];
        }
        if (c1_hi < cnt) {
            size_t fl = smFlat[c1_hi];
            moe_partials[fl * hidden + row_base + g] = acc1[1];
            moe_partials[fl * hidden + row_base + g + 8u] = acc1[3];
        }
    }
}

// Double-buffered 64x64 shared-memory tiled hardware block-scaled `sm_121a` FP8 TC GEMM
// (`rows`/`cols` divisible by 32) with register-prefetched next K=64 tile and L2 CTA swizzling.
// Grid: `(ceil(rows / 64), ceil(batch / 64), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_fp8_tc_gemm_b64(
    const unsigned char* __restrict__ w_vals,
    const unsigned char* __restrict__ w_scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    unsigned int accumulate
) {
    __shared__ unsigned char smA[2][64][80];
    __shared__ unsigned char smB[2][64][80];
    __shared__ unsigned char smSA[2][2][2];
    __shared__ unsigned char smSB[2][64][2];

    unsigned int tiles_m = gridDim.x;
    unsigned int tiles_n = gridDim.y;
    unsigned int linear = blockIdx.y * tiles_m + blockIdx.x;
    constexpr unsigned int GROUP_M = 8u;
    unsigned int group_size = GROUP_M * tiles_n;
    unsigned int group_id = linear / group_size;
    unsigned int first_m = group_id * GROUP_M;
    unsigned int gm = (tiles_m - first_m < GROUP_M) ? (tiles_m - first_m) : GROUP_M;
    unsigned int tile_m = first_m + ((linear % group_size) % gm);
    unsigned int tile_n = (linear % group_size) / gm;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wy = warp >> 1;
    unsigned int wx = warp & 1u;
    unsigned int g = lane >> 2;
    unsigned int k4 = (lane & 3u) << 2;

    unsigned int row_block = tile_m * 64u;
    unsigned int tok_block = tile_n * 64u;
    unsigned int sb = cols >> 5;

    float acc[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    unsigned int l_r = tid >> 2;
    unsigned int l_c = (tid & 3u) << 4;
    unsigned int gr0 = row_block + l_r;
    unsigned int gr1 = gr0 + 32u;
    unsigned int gt0 = tok_block + l_r;
    unsigned int gt1 = gt0 + 32u;

    auto load_tile_to_regs = [&](unsigned int kb,
                                 uint4& va0, uint4& va1, uint4& vb0, uint4& vb1,
                                 unsigned char& sa, unsigned char& sb0, unsigned char& sb1) {
        unsigned int k_off = kb << 5;
        bool has_k1 = (kb + 1u) < sb;
        va0 = (gr0 < rows && (l_c < 32u || has_k1))
            ? __ldg(reinterpret_cast<const uint4*>(w_vals + (size_t)gr0 * cols + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        va1 = (gr1 < rows && (l_c < 32u || has_k1))
            ? __ldg(reinterpret_cast<const uint4*>(w_vals + (size_t)gr1 * cols + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        vb0 = (gt0 < batch && (l_c < 32u || has_k1))
            ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)gt0 * cols + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        vb1 = (gt1 < batch && (l_c < 32u || has_k1))
            ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)gt1 * cols + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 4u) {
            unsigned int rb = (row_block >> 5) + (tid >> 1);
            unsigned int ks = tid & 1u;
            sa = (rb * 32u < rows && (kb + ks) < sb) ? __ldg(&w_scales[(size_t)rb * sb + kb + ks]) : 127u;
        }
        if (tid < 64u) {
            unsigned int gt = tok_block + tid;
            sb0 = (gt < batch) ? ds_f32_pow2_to_ue8m0(__ldg(&x_scales[(size_t)gt * sb + kb])) : 127u;
            sb1 = (gt < batch && has_k1) ? ds_f32_pow2_to_ue8m0(__ldg(&x_scales[(size_t)gt * sb + kb + 1u])) : 127u;
        }
    };
    auto store_tile_to_smem = [&](unsigned int buf,
                                  uint4 va0, uint4 va1, uint4 vb0, uint4 vb1,
                                  unsigned char sa, unsigned char sb0, unsigned char sb1) {
        *reinterpret_cast<uint4*>(&smA[buf][l_r][l_c]) = va0;
        *reinterpret_cast<uint4*>(&smA[buf][l_r + 32u][l_c]) = va1;
        *reinterpret_cast<uint4*>(&smB[buf][l_r][l_c]) = vb0;
        *reinterpret_cast<uint4*>(&smB[buf][l_r + 32u][l_c]) = vb1;
        if (tid < 4u) smSA[buf][tid >> 1][tid & 1u] = sa;
        if (tid < 64u) {
            smSB[buf][tid][0] = sb0;
            smSB[buf][tid][1] = sb1;
        }
    };

    if (sb > 0u) {
        uint4 va0, va1, vb0, vb1;
        unsigned char sa = 127u, sb0 = 127u, sb1 = 127u;
        load_tile_to_regs(0u, va0, va1, vb0, vb1, sa, sb0, sb1);
        store_tile_to_smem(0u, va0, va1, vb0, vb1, sa, sb0, sb1);
        __syncthreads();
    }

    unsigned int cur = 0u;
    for (unsigned int kb = 0u; kb < sb; kb += 2u) {
        unsigned int nxt = cur ^ 1u;
        bool has_next = (kb + 2u) < sb;
        uint4 p_a0, p_a1, p_b0, p_b1;
        unsigned char p_sa = 127u, p_sb0 = 127u, p_sb1 = 127u;
        if (has_next) {
            load_tile_to_regs(kb + 2u, p_a0, p_a1, p_b0, p_b1, p_sa, p_sb0, p_sb1);
        }

        #pragma unroll
        for (unsigned int ks = 0u; ks < 2u; ++ks) {
            unsigned int ko = ks << 5;
            unsigned int sfa = (unsigned int)smSA[cur][wy][ks];
            unsigned int a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (unsigned int m = 0u; m < 2u; ++m) {
                unsigned int r0 = wy * 32u + m * 16u + g;
                unsigned int r1 = r0 + 8u;
                a0[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r0][ko + k4]);
                a1[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r1][ko + k4]);
                a2[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r0][ko + 16u + k4]);
                a3[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r1][ko + 16u + k4]);
            }
            #pragma unroll
            for (unsigned int n = 0u; n < 4u; ++n) {
                unsigned int tn = wx * 32u + n * 8u + g;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smB[cur][tn][ko + k4]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smB[cur][tn][ko + 16u + k4]);
                unsigned int sfb = (unsigned int)smSB[cur][tn][ks];
                ds_mma_mxf8_fp8_m16n8k32(acc[0][n][0], acc[0][n][1], acc[0][n][2], acc[0][n][3],
                                         a0[0], a1[0], a2[0], a3[0], b0, b1, sfa, sfb);
                ds_mma_mxf8_fp8_m16n8k32(acc[1][n][0], acc[1][n][1], acc[1][n][2], acc[1][n][3],
                                         a0[1], a1[1], a2[1], a3[1], b0, b1, sfa, sfb);
            }
        }
        if (has_next) {
            store_tile_to_smem(nxt, p_a0, p_a1, p_b0, p_b1, p_sa, p_sb0, p_sb1);
            __syncthreads();
            cur = nxt;
        }
    }

    unsigned int col0 = (lane & 3u) << 1;
    #pragma unroll
    for (unsigned int m = 0u; m < 2u; ++m) {
        unsigned int r0_g = row_block + wy * 32u + m * 16u + g;
        unsigned int r1_g = r0_g + 8u;
        #pragma unroll
        for (unsigned int n = 0u; n < 4u; ++n) {
            unsigned int t0_g = tok_block + wx * 32u + n * 8u + col0;
            unsigned int t1_g = t0_g + 1u;
            if (r0_g < rows) {
                if (t0_g < batch) {
                    size_t idx = (size_t)t0_g * rows + r0_g;
                    if (accumulate) out[idx] += acc[m][n][0]; else out[idx] = acc[m][n][0];
                }
                if (t1_g < batch) {
                    size_t idx = (size_t)t1_g * rows + r0_g;
                    if (accumulate) out[idx] += acc[m][n][1]; else out[idx] = acc[m][n][1];
                }
            }
            if (r1_g < rows) {
                if (t0_g < batch) {
                    size_t idx = (size_t)t0_g * rows + r1_g;
                    if (accumulate) out[idx] += acc[m][n][2]; else out[idx] = acc[m][n][2];
                }
                if (t1_g < batch) {
                    size_t idx = (size_t)t1_g * rows + r1_g;
                    if (accumulate) out[idx] += acc[m][n][3]; else out[idx] = acc[m][n][3];
                }
            }
        }
    }
}

// Double-buffered 128x64 shared-memory tiled hardware block-scaled `sm_121a` FP8 TC GEMM
// (`rows`/`cols` divisible by 32). Halves activation `x_e4m3` traffic vs `b64`, overlaps global
// prefetch with 16 MMAs/warp, and swizzles CTAs across L2 (`GROUP_M = 8`).
// Grid: `(ceil(rows / 128), ceil(batch / 64), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2) void ds_fp8_tc_gemm_b128(
    const unsigned char* __restrict__ w_vals,
    const unsigned char* __restrict__ w_scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    unsigned int accumulate
) {
    __shared__ unsigned char smA[2][128][80];
    __shared__ unsigned char smB[2][64][80];
    __shared__ unsigned char smSA[2][4][2];
    __shared__ unsigned char smSB[2][64][2];

    unsigned int tiles_m = gridDim.x;
    unsigned int tiles_n = gridDim.y;
    unsigned int linear = blockIdx.y * tiles_m + blockIdx.x;
    constexpr unsigned int GROUP_M = 8u;
    unsigned int group_size = GROUP_M * tiles_n;
    unsigned int group_id = linear / group_size;
    unsigned int first_m = group_id * GROUP_M;
    unsigned int gm = (tiles_m - first_m < GROUP_M) ? (tiles_m - first_m) : GROUP_M;
    unsigned int tile_m = first_m + ((linear % group_size) % gm);
    unsigned int tile_n = (linear % group_size) / gm;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wy = warp >> 1; // 0..3 (4 x 32 = 128 rows)
    unsigned int wx = warp & 1u; // 0..1 (2 x 32 = 64 tokens)
    unsigned int g = lane >> 2;
    unsigned int k4 = (lane & 3u) << 2;

    unsigned int row_block = tile_m * 128u;
    unsigned int tok_block = tile_n * 64u;
    unsigned int sb = cols >> 5;

    float acc[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    unsigned int l_r = tid >> 2;       // 0..63
    unsigned int l_c = (tid & 3u) << 4; // 0, 16, 32, 48
    unsigned int gr0 = row_block + l_r;
    unsigned int gr1 = gr0 + 64u;
    unsigned int gt0 = tok_block + l_r;

    auto load_tile_to_regs = [&](unsigned int kb,
                                 uint4& va0, uint4& va1, uint4& vb0,
                                 unsigned char& sa, unsigned char& sb0, unsigned char& sb1) {
        unsigned int k_off = kb << 5;
        bool has_k1 = (kb + 1u) < sb;
        va0 = (gr0 < rows && (l_c < 32u || has_k1))
            ? __ldg(reinterpret_cast<const uint4*>(w_vals + (size_t)gr0 * cols + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        va1 = (gr1 < rows && (l_c < 32u || has_k1))
            ? __ldg(reinterpret_cast<const uint4*>(w_vals + (size_t)gr1 * cols + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        vb0 = (gt0 < batch && (l_c < 32u || has_k1))
            ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)gt0 * cols + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 8u) {
            unsigned int rb = (row_block >> 5) + (tid >> 1);
            unsigned int ks = tid & 1u;
            sa = (rb * 32u < rows && (kb + ks) < sb) ? __ldg(&w_scales[(size_t)rb * sb + kb + ks]) : 127u;
        }
        if (tid < 64u) {
            unsigned int gt = tok_block + tid;
            sb0 = (gt < batch) ? ds_f32_pow2_to_ue8m0(__ldg(&x_scales[(size_t)gt * sb + kb])) : 127u;
            sb1 = (gt < batch && has_k1) ? ds_f32_pow2_to_ue8m0(__ldg(&x_scales[(size_t)gt * sb + kb + 1u])) : 127u;
        }
    };
    auto store_tile_to_smem = [&](unsigned int buf,
                                  uint4 va0, uint4 va1, uint4 vb0,
                                  unsigned char sa, unsigned char sb0, unsigned char sb1) {
        *reinterpret_cast<uint4*>(&smA[buf][l_r][l_c]) = va0;
        *reinterpret_cast<uint4*>(&smA[buf][l_r + 64u][l_c]) = va1;
        *reinterpret_cast<uint4*>(&smB[buf][l_r][l_c]) = vb0;
        if (tid < 8u) smSA[buf][tid >> 1][tid & 1u] = sa;
        if (tid < 64u) {
            smSB[buf][tid][0] = sb0;
            smSB[buf][tid][1] = sb1;
        }
    };

    if (sb > 0u) {
        uint4 va0, va1, vb0;
        unsigned char sa = 127u, sb0 = 127u, sb1 = 127u;
        load_tile_to_regs(0u, va0, va1, vb0, sa, sb0, sb1);
        store_tile_to_smem(0u, va0, va1, vb0, sa, sb0, sb1);
        __syncthreads();
    }

    unsigned int cur = 0u;
    for (unsigned int kb = 0u; kb < sb; kb += 2u) {
        unsigned int nxt = cur ^ 1u;
        bool has_next = (kb + 2u) < sb;
        uint4 p_a0, p_a1, p_b0;
        unsigned char p_sa = 127u, p_sb0 = 127u, p_sb1 = 127u;
        if (has_next) {
            load_tile_to_regs(kb + 2u, p_a0, p_a1, p_b0, p_sa, p_sb0, p_sb1);
        }

        #pragma unroll
        for (unsigned int ks = 0u; ks < 2u; ++ks) {
            unsigned int ko = ks << 5;
            unsigned int sfa = (unsigned int)smSA[cur][wy][ks];
            unsigned int a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (unsigned int m = 0u; m < 2u; ++m) {
                unsigned int r0 = wy * 32u + m * 16u + g;
                unsigned int r1 = r0 + 8u;
                a0[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r0][ko + k4]);
                a1[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r1][ko + k4]);
                a2[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r0][ko + 16u + k4]);
                a3[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r1][ko + 16u + k4]);
            }
            #pragma unroll
            for (unsigned int n = 0u; n < 4u; ++n) {
                unsigned int tn = wx * 32u + n * 8u + g;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smB[cur][tn][ko + k4]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smB[cur][tn][ko + 16u + k4]);
                unsigned int sfb = (unsigned int)smSB[cur][tn][ks];
                ds_mma_mxf8_fp8_m16n8k32(acc[0][n][0], acc[0][n][1], acc[0][n][2], acc[0][n][3],
                                         a0[0], a1[0], a2[0], a3[0], b0, b1, sfa, sfb);
                ds_mma_mxf8_fp8_m16n8k32(acc[1][n][0], acc[1][n][1], acc[1][n][2], acc[1][n][3],
                                         a0[1], a1[1], a2[1], a3[1], b0, b1, sfa, sfb);
            }
        }
        if (has_next) {
            store_tile_to_smem(nxt, p_a0, p_a1, p_b0, p_sa, p_sb0, p_sb1);
            __syncthreads();
            cur = nxt;
        }
    }

    unsigned int col0 = (lane & 3u) << 1;
    #pragma unroll
    for (unsigned int m = 0u; m < 2u; ++m) {
        unsigned int r0_g = row_block + wy * 32u + m * 16u + g;
        unsigned int r1_g = r0_g + 8u;
        #pragma unroll
        for (unsigned int n = 0u; n < 4u; ++n) {
            unsigned int t0_g = tok_block + wx * 32u + n * 8u + col0;
            unsigned int t1_g = t0_g + 1u;
            if (r0_g < rows) {
                if (t0_g < batch) {
                    size_t idx = (size_t)t0_g * rows + r0_g;
                    if (accumulate) out[idx] += acc[m][n][0]; else out[idx] = acc[m][n][0];
                }
                if (t1_g < batch) {
                    size_t idx = (size_t)t1_g * rows + r0_g;
                    if (accumulate) out[idx] += acc[m][n][1]; else out[idx] = acc[m][n][1];
                }
            }
            if (r1_g < rows) {
                if (t0_g < batch) {
                    size_t idx = (size_t)t0_g * rows + r1_g;
                    if (accumulate) out[idx] += acc[m][n][2]; else out[idx] = acc[m][n][2];
                }
                if (t1_g < batch) {
                    size_t idx = (size_t)t1_g * rows + r1_g;
                    if (accumulate) out[idx] += acc[m][n][3]; else out[idx] = acc[m][n][3];
                }
            }
        }
    }
}

// Double-buffered 64x64 shared-memory tiled hardware block-scaled `sm_121a` FP8 TC grouped `wo_a`.
// Grid: `(ceil(o_lora_rank / 64), ceil(batch / 64), o_groups)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_grouped_wo_a_fp8_tc_b64(
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    const unsigned char* __restrict__ wo_a_vals,
    const unsigned char* __restrict__ wo_a_scales,
    float* __restrict__ wo_mid,
    unsigned int o_groups,
    unsigned int group_in,
    unsigned int o_lora_rank,
    unsigned int batch
) {
    __shared__ unsigned char smA[2][64][80];
    __shared__ unsigned char smB[2][64][80];
    __shared__ unsigned char smSA[2][2][2];
    __shared__ unsigned char smSB[2][64][2];

    unsigned int og = blockIdx.z;
    if (og >= o_groups) return;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wy = warp >> 1;
    unsigned int wx = warp & 1u;
    unsigned int g = lane >> 2;
    unsigned int k4 = (lane & 3u) << 2;

    unsigned int row_block = blockIdx.x * 64u;
    unsigned int tok_block = blockIdx.y * 64u;
    unsigned int sb = group_in >> 5;
    unsigned int total_in = o_groups * group_in;
    unsigned int total_in_sb = total_in >> 5;
    unsigned int total_out = o_groups * o_lora_rank;
    unsigned int w_row_base = og * o_lora_rank;
    unsigned int x_col_base = og * group_in;
    unsigned int xs_col_base = og * sb;

    float acc[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    unsigned int l_r = tid >> 2;
    unsigned int l_c = (tid & 3u) << 4;
    unsigned int lr0 = row_block + l_r;
    unsigned int lr1 = lr0 + 32u;
    unsigned int gt0 = tok_block + l_r;
    unsigned int gt1 = gt0 + 32u;

    auto load_tile = [&](unsigned int kb,
                         uint4& va0, uint4& va1, uint4& vb0, uint4& vb1,
                         unsigned char& sa, unsigned char& sb0, unsigned char& sb1) {
        unsigned int k_off = kb << 5;
        bool has_k1 = (kb + 1u) < sb;
        bool k_ok = (l_c < 32u || has_k1);
        va0 = (lr0 < o_lora_rank && k_ok)
            ? __ldg(reinterpret_cast<const uint4*>(wo_a_vals + (size_t)(w_row_base + lr0) * group_in + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        va1 = (lr1 < o_lora_rank && k_ok)
            ? __ldg(reinterpret_cast<const uint4*>(wo_a_vals + (size_t)(w_row_base + lr1) * group_in + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        vb0 = (gt0 < batch && k_ok)
            ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)gt0 * total_in + x_col_base + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        vb1 = (gt1 < batch && k_ok)
            ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)gt1 * total_in + x_col_base + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 4u) {
            unsigned int rb = ((w_row_base + row_block) >> 5) + (tid >> 1);
            unsigned int ks = tid & 1u;
            sa = ((row_block + (tid >> 1) * 32u) < o_lora_rank && (kb + ks) < sb)
                ? __ldg(&wo_a_scales[(size_t)rb * sb + kb + ks]) : 127u;
        }
        if (tid < 64u) {
            unsigned int gt = tok_block + tid;
            sb0 = (gt < batch)
                ? ds_f32_pow2_to_ue8m0(__ldg(&x_scales[(size_t)gt * total_in_sb + xs_col_base + kb])) : 127u;
            sb1 = (gt < batch && has_k1)
                ? ds_f32_pow2_to_ue8m0(__ldg(&x_scales[(size_t)gt * total_in_sb + xs_col_base + kb + 1u])) : 127u;
        }
    };
    auto store_tile = [&](unsigned int buf,
                          uint4 va0, uint4 va1, uint4 vb0, uint4 vb1,
                          unsigned char sa, unsigned char sb0, unsigned char sb1) {
        *reinterpret_cast<uint4*>(&smA[buf][l_r][l_c]) = va0;
        *reinterpret_cast<uint4*>(&smA[buf][l_r + 32u][l_c]) = va1;
        *reinterpret_cast<uint4*>(&smB[buf][l_r][l_c]) = vb0;
        *reinterpret_cast<uint4*>(&smB[buf][l_r + 32u][l_c]) = vb1;
        if (tid < 4u) smSA[buf][tid >> 1][tid & 1u] = sa;
        if (tid < 64u) {
            smSB[buf][tid][0] = sb0;
            smSB[buf][tid][1] = sb1;
        }
    };

    if (sb > 0u) {
        uint4 va0, va1, vb0, vb1;
        unsigned char sa = 127u, sb0 = 127u, sb1 = 127u;
        load_tile(0u, va0, va1, vb0, vb1, sa, sb0, sb1);
        store_tile(0u, va0, va1, vb0, vb1, sa, sb0, sb1);
        __syncthreads();
    }

    unsigned int cur = 0u;
    for (unsigned int kb = 0u; kb < sb; kb += 2u) {
        unsigned int nxt = cur ^ 1u;
        bool has_next = (kb + 2u) < sb;
        uint4 p_a0, p_a1, p_b0, p_b1;
        unsigned char p_sa = 127u, p_sb0 = 127u, p_sb1 = 127u;
        if (has_next) {
            load_tile(kb + 2u, p_a0, p_a1, p_b0, p_b1, p_sa, p_sb0, p_sb1);
        }

        #pragma unroll
        for (unsigned int ks = 0u; ks < 2u; ++ks) {
            unsigned int ko = ks << 5;
            unsigned int sfa = (unsigned int)smSA[cur][wy][ks];
            unsigned int a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (unsigned int m = 0u; m < 2u; ++m) {
                unsigned int r0 = wy * 32u + m * 16u + g;
                unsigned int r1 = r0 + 8u;
                a0[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r0][ko + k4]);
                a1[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r1][ko + k4]);
                a2[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r0][ko + 16u + k4]);
                a3[m] = *reinterpret_cast<const unsigned int*>(&smA[cur][r1][ko + 16u + k4]);
            }
            #pragma unroll
            for (unsigned int n = 0u; n < 4u; ++n) {
                unsigned int tn = wx * 32u + n * 8u + g;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smB[cur][tn][ko + k4]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smB[cur][tn][ko + 16u + k4]);
                unsigned int sfb = (unsigned int)smSB[cur][tn][ks];
                ds_mma_mxf8_fp8_m16n8k32(acc[0][n][0], acc[0][n][1], acc[0][n][2], acc[0][n][3],
                                         a0[0], a1[0], a2[0], a3[0], b0, b1, sfa, sfb);
                ds_mma_mxf8_fp8_m16n8k32(acc[1][n][0], acc[1][n][1], acc[1][n][2], acc[1][n][3],
                                         a0[1], a1[1], a2[1], a3[1], b0, b1, sfa, sfb);
            }
        }
        if (has_next) {
            store_tile(nxt, p_a0, p_a1, p_b0, p_b1, p_sa, p_sb0, p_sb1);
            __syncthreads();
            cur = nxt;
        }
    }

    unsigned int col0 = (lane & 3u) << 1;
    #pragma unroll
    for (unsigned int m = 0u; m < 2u; ++m) {
        unsigned int lr0 = row_block + wy * 32u + m * 16u + g;
        unsigned int lr1 = lr0 + 8u;
        #pragma unroll
        for (unsigned int n = 0u; n < 4u; ++n) {
            unsigned int gt0 = tok_block + wx * 32u + n * 8u + col0;
            unsigned int gt1 = gt0 + 1u;
            if (lr0 < o_lora_rank) {
                if (gt0 < batch) wo_mid[(size_t)gt0 * total_out + w_row_base + lr0] = acc[m][n][0];
                if (gt1 < batch) wo_mid[(size_t)gt1 * total_out + w_row_base + lr0] = acc[m][n][1];
            }
            if (lr1 < o_lora_rank) {
                if (gt0 < batch) wo_mid[(size_t)gt0 * total_out + w_row_base + lr1] = acc[m][n][2];
                if (gt1 < batch) wo_mid[(size_t)gt1 * total_out + w_row_base + lr1] = acc[m][n][3];
            }
        }
    }
}

// 64x64 shared-memory tiled `sm_121a` BF16 TC GEMM (`cols` divisible by 32).
// Grid: `(ceil(rows / 64), ceil(batch / 64), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_bf16_tc_gemm_b64(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch,
    unsigned int accumulate
) {
    __shared__ unsigned short smA[64][32];
    __shared__ unsigned short smB[64][32];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wy = warp >> 1;
    unsigned int wx = warp & 1u;
    unsigned int g = lane >> 2;
    unsigned int k2 = (lane & 3u) << 1;

    unsigned int row_block = blockIdx.x * 64u;
    unsigned int tok_block = blockIdx.y * 64u;

    float acc[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    unsigned int l_r = tid >> 2;
    unsigned int l_c = (tid & 3u) << 3;

    for (unsigned int k = 0u; k < cols; k += 32u) {
        unsigned int gr0 = row_block + l_r;
        unsigned int gr1 = gr0 + 32u;
        uint4 va0 = (gr0 < rows && k + l_c < cols)
            ? __ldg(reinterpret_cast<const uint4*>(w + (size_t)gr0 * cols + k + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        uint4 va1 = (gr1 < rows && k + l_c < cols)
            ? __ldg(reinterpret_cast<const uint4*>(w + (size_t)gr1 * cols + k + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smA[l_r][l_c]) = va0;
        *reinterpret_cast<uint4*>(&smA[l_r + 32u][l_c]) = va1;

        unsigned int gt0 = tok_block + l_r;
        unsigned int gt1 = gt0 + 32u;
        #pragma unroll
        for (unsigned int i = 0u; i < 8u; ++i) {
            smB[l_r][l_c + i] = (gt0 < batch && k + l_c + i < cols)
                ? ds_f32_to_bf16_rne(__ldg(&x[(size_t)gt0 * cols + k + l_c + i])) : 0u;
            smB[l_r + 32u][l_c + i] = (gt1 < batch && k + l_c + i < cols)
                ? ds_f32_to_bf16_rne(__ldg(&x[(size_t)gt1 * cols + k + l_c + i])) : 0u;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int ks = 0u; ks < 2u; ++ks) {
            unsigned int ko = ks << 4;
            unsigned int a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (unsigned int m = 0u; m < 2u; ++m) {
                unsigned int r0 = wy * 32u + m * 16u + g;
                unsigned int r1 = r0 + 8u;
                a0[m] = *reinterpret_cast<const unsigned int*>(&smA[r0][ko + k2]);
                a1[m] = *reinterpret_cast<const unsigned int*>(&smA[r1][ko + k2]);
                a2[m] = *reinterpret_cast<const unsigned int*>(&smA[r0][ko + 8u + k2]);
                a3[m] = *reinterpret_cast<const unsigned int*>(&smA[r1][ko + 8u + k2]);
            }
            #pragma unroll
            for (unsigned int n = 0u; n < 4u; ++n) {
                unsigned int tn = wx * 32u + n * 8u + g;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smB[tn][ko + k2]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smB[tn][ko + 8u + k2]);
                ds_mma_m16n8k16_bf16(acc[0][n][0], acc[0][n][1], acc[0][n][2], acc[0][n][3],
                                     a0[0], a1[0], a2[0], a3[0], b0, b1);
                ds_mma_m16n8k16_bf16(acc[1][n][0], acc[1][n][1], acc[1][n][2], acc[1][n][3],
                                     a0[1], a1[1], a2[1], a3[1], b0, b1);
            }
        }
        __syncthreads();
    }

    unsigned int col0 = (lane & 3u) << 1;
    #pragma unroll
    for (unsigned int m = 0u; m < 2u; ++m) {
        unsigned int gr0 = row_block + wy * 32u + m * 16u + g;
        unsigned int gr1 = gr0 + 8u;
        #pragma unroll
        for (unsigned int n = 0u; n < 4u; ++n) {
            unsigned int gt0 = tok_block + wx * 32u + n * 8u + col0;
            unsigned int gt1 = gt0 + 1u;
            if (gr0 < rows) {
                if (gt0 < batch) {
                    size_t idx = (size_t)gt0 * rows + gr0;
                    if (accumulate) out[idx] += acc[m][n][0]; else out[idx] = acc[m][n][0];
                }
                if (gt1 < batch) {
                    size_t idx = (size_t)gt1 * rows + gr0;
                    if (accumulate) out[idx] += acc[m][n][1]; else out[idx] = acc[m][n][1];
                }
            }
            if (gr1 < rows) {
                if (gt0 < batch) {
                    size_t idx = (size_t)gt0 * rows + gr1;
                    if (accumulate) out[idx] += acc[m][n][2]; else out[idx] = acc[m][n][2];
                }
                if (gt1 < batch) {
                    size_t idx = (size_t)gt1 * rows + gr1;
                    if (accumulate) out[idx] += acc[m][n][3]; else out[idx] = acc[m][n][3];
                }
            }
        }
    }
}

// Native `sm_121a` BF16 Tensor Core Sparse FlashMQA (`head_dim == 512`, 16 heads x 16 KV slots/tile).
// Both `win_kv`/`batch_kv` (FP8-UE8M0) and `comp_kv` (FP4-E4M3) are bit-exact in BF16.
// Supports Split-K (`num_splits > 1`) writing to `partial_{o,m,l}` for `ds_sparse_attn_combine_batch`.
// Grid: `(ceil(n_heads / 16), num_splits, batch)`, Block: `(128, 1, 1)`.
template <bool FP4_COMP_KV>
__device__ __forceinline__ void ds_sparse_flash_mqa_tc_d512_impl(
    const float* __restrict__ q,
    const float* __restrict__ win_kv,
    const float* __restrict__ batch_kv,
    const void* __restrict__ comp_kv_raw,
    const float* __restrict__ attn_sink,
    const int* __restrict__ all_idxs,
    float* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    unsigned int n_heads,
    unsigned int win_size,
    unsigned int batch_kv_len,
    unsigned int all_idxs_stride,
    unsigned int n_slots,
    unsigned int num_splits,
    float inv_sqrt_d
) {
    constexpr unsigned int D = 512u;
    constexpr unsigned int KV_STRIDE = 520u;
    __shared__ unsigned short smQ[16][D];
    __shared__ unsigned short smKV[16][KV_STRIDE];
    __shared__ float smScorePart[2][16][16];
    __shared__ unsigned short smP[16][16];
    __shared__ float smAlpha[16];
    __shared__ int smValid[16];
    __shared__ float smM[16];
    __shared__ float smL[16];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k2 = (lane & 3u) << 1;

    unsigned int h_base = blockIdx.x * 16u;
    unsigned int split = blockIdx.y;
    unsigned int tok = blockIdx.z;
    const float* q_tok = q + (size_t)tok * n_heads * D;

    for (unsigned int idx = tid * 4u; idx < 16u * D; idx += 128u * 4u) {
        unsigned int h = idx >> 9;
        unsigned int d = idx & 511u;
        if (h_base + h < n_heads) {
            float4 v = __ldg(reinterpret_cast<const float4*>(q_tok + (size_t)(h_base + h) * D + d));
            smQ[h][d]      = ds_f32_to_bf16_rne(v.x);
            smQ[h][d + 1u] = ds_f32_to_bf16_rne(v.y);
            smQ[h][d + 2u] = ds_f32_to_bf16_rne(v.z);
            smQ[h][d + 3u] = ds_f32_to_bf16_rne(v.w);
        } else {
            smQ[h][d] = smQ[h][d + 1u] = smQ[h][d + 2u] = smQ[h][d + 3u] = 0u;
        }
    }
    if (tid < 16u) {
        smM[tid] = -3.402823466e+38f;
        smL[tid] = 0.0f;
    }
    __syncthreads();

    float o[16][4];
    #pragma unroll
    for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.0f;

    const int* idxs_tok = all_idxs + (size_t)tok * all_idxs_stride;
    unsigned int comp_base = win_size + batch_kv_len;
    unsigned int per_split = (n_slots + num_splits - 1u) / num_splits;
    unsigned int s_start = split * per_split;
    unsigned int s_end = s_start + per_split;
    if (s_end > n_slots) s_end = n_slots;

    unsigned int qk_kv_base = (warp >> 1) * 8u;
    unsigned int qk_d_base  = (warp & 1u) * 256u;
    unsigned int qk_d_half  = (warp & 1u);

    for (unsigned int tile_base = s_start; tile_base < s_end; tile_base += 16u) {
        #pragma unroll
        for (unsigned int s_local = 0u; s_local < 4u; ++s_local) {
            unsigned int slot_i = warp * 4u + s_local;
            unsigned int s_idx = tile_base + slot_i;
            int slot = (s_idx < s_end) ? __ldg(&idxs_tok[s_idx]) : -1;
            if (lane == 0u) smValid[slot_i] = (slot >= 0) ? 1 : 0;
            unsigned short* dst = smKV[slot_i];
            if (slot >= 0) {
                unsigned int us = (unsigned int)slot;
                if (us < comp_base) {
                    const float4* src = reinterpret_cast<const float4*>(
                        (us < win_size) ? (win_kv + (size_t)us * D) : (batch_kv + (size_t)(us - win_size) * D));
                    #pragma unroll
                    for (unsigned int k = 0u; k < 4u; ++k) {
                        unsigned int i = lane + k * 32u;
                        float4 v = __ldg(&src[i]);
                        unsigned int p0 = (__float_as_uint(v.x) >> 16) | (__float_as_uint(v.y) & 0xffff0000u);
                        unsigned int p1 = (__float_as_uint(v.z) >> 16) | (__float_as_uint(v.w) & 0xffff0000u);
                        *reinterpret_cast<uint2*>(dst + i * 4u) = make_uint2(p0, p1);
                    }
                } else {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const unsigned short*>(comp_kv_raw) + (size_t)(us - comp_base) * D);
                    if constexpr (FP4_COMP_KV) {
                        const unsigned char* row_ptr =
                            reinterpret_cast<const unsigned char*>(comp_kv_raw) + (size_t)(us - comp_base) * 288u;
                        ds_decode_nvfp4_e4m3_to_bf16x16(row_ptr, lane, dst);
                    } else {
                        #pragma unroll
                        for (unsigned int k = 0u; k < 2u; ++k) {
                            unsigned int i = lane + k * 32u;
                            *reinterpret_cast<uint4*>(dst + i * 8u) = __ldg(&src[i]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (unsigned int k = 0u; k < 2u; ++k) {
                    unsigned int i = lane + k * 32u;
                    *reinterpret_cast<uint4*>(dst + i * 8u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        bool any_valid = false;
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (smValid[j]) any_valid = true;
        if (!any_valid) { __syncthreads(); continue; }

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        unsigned int r0 = g, r1 = g + 8u;
        unsigned int kv_r = qk_kv_base + g;
        #pragma unroll
        for (unsigned int d = 0u; d < 256u; d += 16u) {
            unsigned int doff = qk_d_base + d;
            unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smQ[r0][doff + k2]);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smQ[r1][doff + k2]);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smQ[r0][doff + 8u + k2]);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smQ[r1][doff + 8u + k2]);
            unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smKV[kv_r][doff + k2]);
            unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smKV[kv_r][doff + 8u + k2]);
            ds_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        }
        unsigned int c0 = qk_kv_base + ((lane & 3u) << 1);
        smScorePart[qk_d_half][r0][c0]      = s0;
        smScorePart[qk_d_half][r0][c0 + 1u] = s1;
        smScorePart[qk_d_half][r1][c0]      = s2;
        smScorePart[qk_d_half][r1][c0 + 1u] = s3;
        __syncthreads();

        if (tid < 16u) {
            float m_old = smM[tid];
            float m_new = m_old;
            float sc[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (smValid[j]) {
                    float v = (smScorePart[0][tid][j] + smScorePart[1][tid][j]) * inv_sqrt_d;
                    sc[j] = v;
                    m_new = fmaxf(m_new, v);
                } else {
                    sc[j] = -3.402823466e+38f;
                }
            }
            float alpha = (m_old == -3.402823466e+38f) ? 0.0f : expf(m_old - m_new);
            float l_new = smL[tid] * alpha;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float w = smValid[j] ? expf(sc[j] - m_new) : 0.0f;
                l_new += w;
                smP[tid][j] = ds_f32_to_bf16_rne(w);
            }
            smM[tid] = m_new;
            smL[tid] = l_new;
            smAlpha[tid] = alpha;
        }
        __syncthreads();

        float a_r0 = smAlpha[r0];
        float a_r1 = smAlpha[r1];
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            o[t][0] *= a_r0;
            o[t][1] *= a_r0;
            o[t][2] *= a_r1;
            o[t][3] *= a_r1;
        }

        unsigned int pa0 = *reinterpret_cast<const unsigned int*>(&smP[r0][k2]);
        unsigned int pa1 = *reinterpret_cast<const unsigned int*>(&smP[r1][k2]);
        unsigned int pa2 = *reinterpret_cast<const unsigned int*>(&smP[r0][8u + k2]);
        unsigned int pa3 = *reinterpret_cast<const unsigned int*>(&smP[r1][8u + k2]);
        unsigned int d_warp_base = warp * 128u;
        #pragma unroll
        for (unsigned int t = 0u; t < 16u; ++t) {
            unsigned int col_d = d_warp_base + t * 8u + g;
            unsigned int vb0 = (unsigned int)smKV[k2][col_d]      | ((unsigned int)smKV[k2 + 1u][col_d] << 16);
            unsigned int vb1 = (unsigned int)smKV[k2 + 8u][col_d] | ((unsigned int)smKV[k2 + 9u][col_d] << 16);
            ds_mma_m16n8k16_bf16(o[t][0], o[t][1], o[t][2], o[t][3], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    unsigned int r0 = g, r1 = g + 8u;
    unsigned int d0 = warp * 128u + ((lane & 3u) << 1);
    if (num_splits == 1u) {
        float* out_tok = out + (size_t)tok * n_heads * D;
        float inv_l0 = (h_base + r0 < n_heads && smL[r0] > 0.0f)
            ? (1.0f / (smL[r0] + expf(__ldg(&attn_sink[h_base + r0]) - smM[r0]))) : 0.0f;
        float inv_l1 = (h_base + r1 < n_heads && smL[r1] > 0.0f)
            ? (1.0f / (smL[r1] + expf(__ldg(&attn_sink[h_base + r1]) - smM[r1]))) : 0.0f;
        #pragma unroll
        for (unsigned int t = 0u; t < 16u; ++t) {
            unsigned int col = d0 + t * 8u;
            if (h_base + r0 < n_heads) {
                out_tok[(size_t)(h_base + r0) * D + col]      = o[t][0] * inv_l0;
                out_tok[(size_t)(h_base + r0) * D + col + 1u] = o[t][1] * inv_l0;
            }
            if (h_base + r1 < n_heads) {
                out_tok[(size_t)(h_base + r1) * D + col]      = o[t][2] * inv_l1;
                out_tok[(size_t)(h_base + r1) * D + col + 1u] = o[t][3] * inv_l1;
            }
        }
    } else {
        size_t base_sh = ((size_t)tok * num_splits + split) * n_heads;
        if (tid < 16u && h_base + tid < n_heads) {
            size_t pm_idx = base_sh + (h_base + tid);
            partial_m[pm_idx] = smM[tid];
            partial_l[pm_idx] = smL[tid];
        }
        size_t po0_base = (base_sh + (h_base + r0)) * D;
        size_t po1_base = (base_sh + (h_base + r1)) * D;
        #pragma unroll
        for (unsigned int t = 0u; t < 16u; ++t) {
            unsigned int col = d0 + t * 8u;
            if (h_base + r0 < n_heads) {
                partial_o[po0_base + col]      = o[t][0];
                partial_o[po0_base + col + 1u] = o[t][1];
            }
            if (h_base + r1 < n_heads) {
                partial_o[po1_base + col]      = o[t][2];
                partial_o[po1_base + col + 1u] = o[t][3];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void ds_sparse_flash_mqa_tc_d512(
    const float* __restrict__ q,
    const float* __restrict__ win_kv,
    const float* __restrict__ batch_kv,
    const unsigned short* __restrict__ comp_kv,
    const float* __restrict__ attn_sink,
    const int* __restrict__ all_idxs,
    float* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    unsigned int n_heads,
    unsigned int win_size,
    unsigned int batch_kv_len,
    unsigned int all_idxs_stride,
    unsigned int n_slots,
    unsigned int num_splits,
    float inv_sqrt_d
) {
    ds_sparse_flash_mqa_tc_d512_impl<false>(
        q, win_kv, batch_kv, comp_kv, attn_sink, all_idxs, out, partial_o, partial_m, partial_l,
        n_heads, win_size, batch_kv_len, all_idxs_stride, n_slots, num_splits, inv_sqrt_d
    );
}

extern "C" __global__ __launch_bounds__(128, 2) void ds_sparse_flash_mqa_tc_d512_fp4(
    const float* __restrict__ q,
    const float* __restrict__ win_kv,
    const float* __restrict__ batch_kv,
    const unsigned char* __restrict__ comp_kv,
    const float* __restrict__ attn_sink,
    const int* __restrict__ all_idxs,
    float* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    unsigned int n_heads,
    unsigned int win_size,
    unsigned int batch_kv_len,
    unsigned int all_idxs_stride,
    unsigned int n_slots,
    unsigned int num_splits,
    float inv_sqrt_d
) {
    ds_sparse_flash_mqa_tc_d512_impl<true>(
        q, win_kv, batch_kv, comp_kv, attn_sink, all_idxs, out, partial_o, partial_m, partial_l,
        n_heads, win_size, batch_kv_len, all_idxs_stride, n_slots, num_splits, inv_sqrt_d
    );
}

// Double-buffered bank-conflict-free 64x64 shared-memory tiled hardware block-scaled `sm_121a`
// FP8 TC fused gate + up + capped SwiGLU.
// Grid: `(ceil(inter / 64), ceil(batch / 64), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ void ds_fp8_tc_gate_up_silu_b64(
    const unsigned char* __restrict__ w1_vals,
    const unsigned char* __restrict__ w1_scales,
    const unsigned char* __restrict__ w3_vals,
    const unsigned char* __restrict__ w3_scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int inter,
    unsigned int hidden,
    unsigned int batch,
    float limit
) {
    __shared__ unsigned char smA1[2][64][80];
    __shared__ unsigned char smA3[2][64][80];
    __shared__ unsigned char smB[2][64][80];
    __shared__ unsigned char smSA1[2][2][2];
    __shared__ unsigned char smSA3[2][2][2];
    __shared__ unsigned char smSB[2][64][2];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int wy = warp >> 1;
    unsigned int wx = warp & 1u;
    unsigned int g = lane >> 2;
    unsigned int k4 = (lane & 3u) << 2;

    unsigned int row_block = blockIdx.x * 64u;
    unsigned int tok_block = blockIdx.y * 64u;
    unsigned int sb = hidden >> 5;

    float acc_g[2][4][4];
    float acc_u[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc_g[m][n][0] = acc_g[m][n][1] = acc_g[m][n][2] = acc_g[m][n][3] = 0.0f;
            acc_u[m][n][0] = acc_u[m][n][1] = acc_u[m][n][2] = acc_u[m][n][3] = 0.0f;
        }

    unsigned int l_r = tid >> 2;
    unsigned int l_c = (tid & 3u) << 4;
    unsigned int gr0 = row_block + l_r;
    unsigned int gr1 = gr0 + 32u;
    unsigned int gt0 = tok_block + l_r;
    unsigned int gt1 = gt0 + 32u;

    auto load_tile_to_smem = [&](unsigned int buf, unsigned int kb) {
        unsigned int k_off = kb << 5;
        bool has_k1 = (kb + 1u) < sb;
        bool k_ok = (l_c < 32u || has_k1);
        *reinterpret_cast<uint4*>(&smA1[buf][l_r][l_c]) = (gr0 < inter && k_ok)
            ? __ldg(reinterpret_cast<const uint4*>(w1_vals + (size_t)gr0 * hidden + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smA1[buf][l_r + 32u][l_c]) = (gr1 < inter && k_ok)
            ? __ldg(reinterpret_cast<const uint4*>(w1_vals + (size_t)gr1 * hidden + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smA3[buf][l_r][l_c]) = (gr0 < inter && k_ok)
            ? __ldg(reinterpret_cast<const uint4*>(w3_vals + (size_t)gr0 * hidden + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smA3[buf][l_r + 32u][l_c]) = (gr1 < inter && k_ok)
            ? __ldg(reinterpret_cast<const uint4*>(w3_vals + (size_t)gr1 * hidden + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smB[buf][l_r][l_c]) = (gt0 < batch && k_ok)
            ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)gt0 * hidden + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smB[buf][l_r + 32u][l_c]) = (gt1 < batch && k_ok)
            ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)gt1 * hidden + k_off + l_c))
            : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 4u) {
            unsigned int rb = (row_block >> 5) + (tid >> 1);
            unsigned int ks = tid & 1u;
            bool ok = (rb * 32u < inter && (kb + ks) < sb);
            smSA1[buf][tid >> 1][ks] = ok ? __ldg(&w1_scales[(size_t)rb * sb + kb + ks]) : 127u;
            smSA3[buf][tid >> 1][ks] = ok ? __ldg(&w3_scales[(size_t)rb * sb + kb + ks]) : 127u;
        }
        if (tid < 64u) {
            unsigned int gt = tok_block + tid;
            smSB[buf][tid][0] = (gt < batch) ? ds_f32_pow2_to_ue8m0(__ldg(&x_scales[(size_t)gt * sb + kb])) : 127u;
            smSB[buf][tid][1] = (gt < batch && has_k1) ? ds_f32_pow2_to_ue8m0(__ldg(&x_scales[(size_t)gt * sb + kb + 1u])) : 127u;
        }
    };

    if (sb > 0u) {
        load_tile_to_smem(0u, 0u);
        __syncthreads();
    }

    unsigned int cur = 0u;
    for (unsigned int kb = 0u; kb < sb; kb += 2u) {
        unsigned int nxt = cur ^ 1u;
        bool has_next = (kb + 2u) < sb;

        #pragma unroll
        for (unsigned int ks = 0u; ks < 2u; ++ks) {
            unsigned int ko = ks << 5;
            unsigned int sfa1 = (unsigned int)smSA1[cur][wy][ks];
            unsigned int sfa3 = (unsigned int)smSA3[cur][wy][ks];
            unsigned int a1_0[2], a1_1[2], a1_2[2], a1_3[2];
            unsigned int a3_0[2], a3_1[2], a3_2[2], a3_3[2];
            #pragma unroll
            for (unsigned int m = 0u; m < 2u; ++m) {
                unsigned int r0 = wy * 32u + m * 16u + g;
                unsigned int r1 = r0 + 8u;
                a1_0[m] = *reinterpret_cast<const unsigned int*>(&smA1[cur][r0][ko + k4]);
                a1_1[m] = *reinterpret_cast<const unsigned int*>(&smA1[cur][r1][ko + k4]);
                a1_2[m] = *reinterpret_cast<const unsigned int*>(&smA1[cur][r0][ko + 16u + k4]);
                a1_3[m] = *reinterpret_cast<const unsigned int*>(&smA1[cur][r1][ko + 16u + k4]);
                a3_0[m] = *reinterpret_cast<const unsigned int*>(&smA3[cur][r0][ko + k4]);
                a3_1[m] = *reinterpret_cast<const unsigned int*>(&smA3[cur][r1][ko + k4]);
                a3_2[m] = *reinterpret_cast<const unsigned int*>(&smA3[cur][r0][ko + 16u + k4]);
                a3_3[m] = *reinterpret_cast<const unsigned int*>(&smA3[cur][r1][ko + 16u + k4]);
            }
            #pragma unroll
            for (unsigned int n = 0u; n < 4u; ++n) {
                unsigned int tn = wx * 32u + n * 8u + g;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smB[cur][tn][ko + k4]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smB[cur][tn][ko + 16u + k4]);
                unsigned int sfb = (unsigned int)smSB[cur][tn][ks];
                ds_mma_mxf8_fp8_m16n8k32(acc_g[0][n][0], acc_g[0][n][1], acc_g[0][n][2], acc_g[0][n][3],
                                         a1_0[0], a1_1[0], a1_2[0], a1_3[0], b0, b1, sfa1, sfb);
                ds_mma_mxf8_fp8_m16n8k32(acc_g[1][n][0], acc_g[1][n][1], acc_g[1][n][2], acc_g[1][n][3],
                                         a1_0[1], a1_1[1], a1_2[1], a1_3[1], b0, b1, sfa1, sfb);
                ds_mma_mxf8_fp8_m16n8k32(acc_u[0][n][0], acc_u[0][n][1], acc_u[0][n][2], acc_u[0][n][3],
                                         a3_0[0], a3_1[0], a3_2[0], a3_3[0], b0, b1, sfa3, sfb);
                ds_mma_mxf8_fp8_m16n8k32(acc_u[1][n][0], acc_u[1][n][1], acc_u[1][n][2], acc_u[1][n][3],
                                         a3_0[1], a3_1[1], a3_2[1], a3_3[1], b0, b1, sfa3, sfb);
            }
        }
        if (has_next) {
            load_tile_to_smem(nxt, kb + 2u);
            __syncthreads();
            cur = nxt;
        }
    }

    unsigned int col0 = (lane & 3u) << 1;
    #pragma unroll
    for (unsigned int m = 0u; m < 2u; ++m) {
        unsigned int gr0 = row_block + wy * 32u + m * 16u + g;
        unsigned int gr1 = gr0 + 8u;
        #pragma unroll
        for (unsigned int n = 0u; n < 4u; ++n) {
            unsigned int gt0 = tok_block + wx * 32u + n * 8u + col0;
            unsigned int gt1 = gt0 + 1u;
            if (gr0 < inter) {
                if (gt0 < batch) out[(size_t)gt0 * inter + gr0] = ds_swiglu_capped(acc_g[m][n][0], acc_u[m][n][0], limit);
                if (gt1 < batch) out[(size_t)gt1 * inter + gr0] = ds_swiglu_capped(acc_g[m][n][1], acc_u[m][n][1], limit);
            }
            if (gr1 < inter) {
                if (gt0 < batch) out[(size_t)gt0 * inter + gr1] = ds_swiglu_capped(acc_g[m][n][2], acc_u[m][n][2], limit);
                if (gt1 < batch) out[(size_t)gt1 * inter + gr1] = ds_swiglu_capped(acc_g[m][n][3], acc_u[m][n][3], limit);
            }
        }
    }
}

// =========================================================================
// Wave 6 Prefill Acceleration Kernels (B up to 2048, 1000+ tok/s on 3x GB10)
// =========================================================================

// Vectorized F32 -> BF16 (RNE) conversion for 2x smaller prefill AllReduce D2H/wire payloads.
// Grid: `((n + 1023) / 1024, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_f32_to_bf16_vec(
    const float* __restrict__ in,
    unsigned short* __restrict__ out,
    unsigned int n
) {
    unsigned int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (base + 4u <= n) {
        float4 v = __ldg(reinterpret_cast<const float4*>(in + base));
        unsigned int p0 = (unsigned int)ds_f32_to_bf16_rne(v.x) | ((unsigned int)ds_f32_to_bf16_rne(v.y) << 16);
        unsigned int p1 = (unsigned int)ds_f32_to_bf16_rne(v.z) | ((unsigned int)ds_f32_to_bf16_rne(v.w) << 16);
        *reinterpret_cast<uint2*>(out + base) = make_uint2(p0, p1);
    } else {
        for (unsigned int i = base; i < n && i < base + 4u; ++i) {
            out[i] = ds_f32_to_bf16_rne(__ldg(&in[i]));
        }
    }
}

// Vectorized BF16 -> F32 conversion after BF16 prefill AllReduce H2D.
// Grid: `((n + 1023) / 1024, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_bf16_to_f32_vec(
    const unsigned short* __restrict__ in,
    float* __restrict__ out,
    unsigned int n
) {
    unsigned int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (base + 4u <= n) {
        uint2 p = __ldg(reinterpret_cast<const uint2*>(in + base));
        float4 v = make_float4(
            ds_bf16_to_f32((unsigned short)(p.x & 0xffffu)),
            ds_bf16_to_f32((unsigned short)(p.x >> 16)),
            ds_bf16_to_f32((unsigned short)(p.y & 0xffffu)),
            ds_bf16_to_f32((unsigned short)(p.y >> 16))
        );
        *reinterpret_cast<float4*>(out + base) = v;
    } else {
        for (unsigned int i = base; i < n && i < base + 4u; ++i) {
            out[i] = ds_bf16_to_f32(__ldg(&in[i]));
        }
    }
}

// Fast asynchronous FP32 zero-fill (replaces `moe_partials` sum when atomic MoE down runs).
// Grid: `((n + 1023) / 1024, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_zero_f32(
    float* __restrict__ out,
    unsigned int n
) {
    unsigned int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (base + 4u <= n) {
        *reinterpret_cast<float4*>(out + base) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        for (unsigned int i = base; i < n && i < base + 4u; ++i) {
            out[i] = 0.0f;
        }
    }
}

// Token-tiled mHC projection + `rstd` (`batch >= 16`): reads `streams[batch, hc_dim]` ONCE
// instead of `mix_hc + 1` times (`25x` less DRAM traffic on `hc_mult = 4`).
// Grid: `((batch + 15) / 16, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_hc_mixes_proj_batch(
    const float* __restrict__ streams,
    const float* __restrict__ hc_fn,
    float* __restrict__ out_mixes,
    float* __restrict__ out_rstd,
    unsigned int hc_mult,
    unsigned int hidden,
    unsigned int batch,
    float norm_eps
) {
    __shared__ float smS[16][128];
    __shared__ float smSq[16][8];
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int mix_hc = (2u + hc_mult) * hc_mult;
    unsigned int hc_dim = hc_mult * hidden;
    unsigned int tok_base = blockIdx.x * 16u;
    unsigned int sub = (tok_base + 16u <= batch) ? 16u : (batch > tok_base ? batch - tok_base : 0u);
    if (sub == 0u) return;

    for (unsigned int m_base = 0u; m_base < mix_hc; m_base += 24u) {
        bool do_rstd = (m_base == 0u);
        float acc[3][16];
        float sq_acc[16];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int t = 0; t < 16; ++t) acc[r][t] = 0.0f;
        }
        #pragma unroll
        for (int t = 0; t < 16; ++t) sq_acc[t] = 0.0f;

        unsigned int row_m[3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) row_m[r] = m_base + warp + (unsigned int)r * 8u;

        for (unsigned int k = 0u; k < hc_dim; k += 128u) {
            #pragma unroll
            for (unsigned int it = 0u; it < 2u; ++it) {
                unsigned int idx4 = tid + it * 256u;
                unsigned int t = idx4 >> 5;
                unsigned int c4 = idx4 & 31u;
                unsigned int col = k + c4 * 4u;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (t < sub && col < hc_dim) {
                    v = __ldg(reinterpret_cast<const float4*>(streams + (size_t)(tok_base + t) * hc_dim + col));
                }
                *reinterpret_cast<float4*>(&smS[t][c4 * 4u]) = v;
                if (do_rstd) {
                    sq_acc[t] = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq_acc[t]))));
                }
            }
            __syncthreads();

            unsigned int wcol = k + lane * 4u;
            bool w_ok = (wcol < hc_dim);
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                unsigned int m = row_m[r];
                if (m < mix_hc && w_ok) {
                    float4 wv = __ldg(reinterpret_cast<const float4*>(hc_fn + (size_t)m * hc_dim + wcol));
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        float4 sv = *reinterpret_cast<const float4*>(&smS[t][lane * 4u]);
                        acc[r][t] = fmaf(sv.x, wv.x, fmaf(sv.y, wv.y, fmaf(sv.z, wv.z, fmaf(sv.w, wv.w, acc[r][t]))));
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            unsigned int m = row_m[r];
            if (m < mix_hc) {
                #pragma unroll
                for (int t = 0; t < 16; ++t) {
                    float v = acc[r][t];
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                    if (lane == 0u && (unsigned int)t < sub) {
                        out_mixes[(size_t)(tok_base + t) * mix_hc + m] = v;
                    }
                }
            }
        }
        if (do_rstd) {
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                float v = sq_acc[t];
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                if (lane == 0u) smSq[t][warp] = v;
            }
            __syncthreads();
            if (tid < sub) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += smSq[tid][w];
                out_rstd[tok_base + tid] = rsqrtf(tot / (float)hc_dim + norm_eps);
            }
            __syncthreads();
        }
    }
}

// Multi-block Sinkhorn-Knopp phase supporting `batch > 1024` (e.g. `batch = 2048`).
// Grid: `((batch + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_hc_mixes_sinkhorn_batch(
    const float* __restrict__ hc_rstd,
    const float* __restrict__ mixes_raw,
    const float* __restrict__ hc_base,
    float scale0,
    float scale1,
    float scale2,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    unsigned int hc_mult,
    unsigned int sinkhorn_iters,
    float hc_eps,
    unsigned int batch
) {
    unsigned int tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= batch) return;
    unsigned int mix_hc = (2u + hc_mult) * hc_mult;
    mixes_raw += (size_t)tok * mix_hc;
    out_pre += (size_t)tok * hc_mult;
    out_post += (size_t)tok * hc_mult;
    out_comb += (size_t)tok * hc_mult * hc_mult;

    float rstd = hc_rstd[tok];
    for (unsigned int j = 0u; j < hc_mult; ++j) {
        float x = mixes_raw[j] * rstd * scale0 + hc_base[j];
        out_pre[j] = 1.0f / (1.0f + expf(-x)) + hc_eps;
    }
    for (unsigned int j = 0u; j < hc_mult; ++j) {
        float x = mixes_raw[j + hc_mult] * rstd * scale1 + hc_base[j + hc_mult];
        out_post[j] = 2.0f / (1.0f + expf(-x));
    }
    float comb[64];
    for (unsigned int j = 0u; j < hc_mult; ++j) {
        float max_v = -3.402823466e+38f;
        for (unsigned int k = 0u; k < hc_mult; ++k) {
            unsigned int idx = j * hc_mult + k + 2u * hc_mult;
            float v = mixes_raw[idx] * rstd * scale2 + hc_base[idx];
            comb[j * hc_mult + k] = v;
            if (v > max_v) max_v = v;
        }
        float sum = 0.0f;
        for (unsigned int k = 0u; k < hc_mult; ++k) {
            float e = expf(comb[j * hc_mult + k] - max_v);
            comb[j * hc_mult + k] = e;
            sum += e;
        }
        for (unsigned int k = 0u; k < hc_mult; ++k) {
            comb[j * hc_mult + k] = comb[j * hc_mult + k] / sum + hc_eps;
        }
    }
    for (unsigned int it = 0u; it < sinkhorn_iters; ++it) {
        if (it > 0u) {
            for (unsigned int j = 0u; j < hc_mult; ++j) {
                float sum = 0.0f;
                for (unsigned int k = 0u; k < hc_mult; ++k) sum += comb[j * hc_mult + k];
                float inv = 1.0f / (sum + hc_eps);
                for (unsigned int k = 0u; k < hc_mult; ++k) comb[j * hc_mult + k] *= inv;
            }
        }
        for (unsigned int k = 0u; k < hc_mult; ++k) {
            float sum = 0.0f;
            for (unsigned int j = 0u; j < hc_mult; ++j) sum += comb[j * hc_mult + k];
            float inv = 1.0f / (sum + hc_eps);
            for (unsigned int j = 0u; j < hc_mult; ++j) comb[j * hc_mult + k] *= inv;
        }
    }
    for (unsigned int i = 0u; i < hc_mult * hc_mult; ++i) out_comb[i] = comb[i];
}

// Batched KV compressor pooling + RMSNorm across all `n_pooled` complete groups in one launch.
// Grid: `(n_pooled, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_compressor_pool_batch(
    const float* __restrict__ kv_in,
    const float* __restrict__ score_in,
    const float* __restrict__ kv_state,
    const float* __restrict__ score_state,
    const float* __restrict__ norm_w,
    float* __restrict__ out_lat,
    unsigned int ratio,
    unsigned int head_dim,
    unsigned int rem0,
    float eps
) {
    __shared__ float smem_p[1024];
    __shared__ float warp_sum[8];
    unsigned int g = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;

    float sq = 0.0f;
    for (unsigned int i = tid; i < head_dim; i += 256u) {
        float val;
        if (ratio == 1u) {
            val = kv_in[(size_t)g * head_dim + i];
        } else {
            float max_s = -3.402823466e+38f;
            for (unsigned int s = 0u; s < ratio; ++s) {
                unsigned int u = g * ratio + s;
                float sc = (u < rem0)
                    ? score_state[(size_t)u * head_dim + i]
                    : score_in[(size_t)(u - rem0) * head_dim + i];
                if (sc > max_s) max_s = sc;
            }
            float sum_e = 0.0f;
            float acc = 0.0f;
            for (unsigned int s = 0u; s < ratio; ++s) {
                unsigned int u = g * ratio + s;
                float sc = (u < rem0)
                    ? score_state[(size_t)u * head_dim + i]
                    : score_in[(size_t)(u - rem0) * head_dim + i];
                float kv = (u < rem0)
                    ? kv_state[(size_t)u * head_dim + i]
                    : kv_in[(size_t)(u - rem0) * head_dim + i];
                float e = expf(sc - max_s);
                sum_e += e;
                acc = fmaf(e, kv, acc);
            }
            val = acc / sum_e;
        }
        smem_p[i] = val;
        sq = fmaf(val, val, sq);
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0u) warp_sum[warp] = sq;
    __syncthreads();
    if (tid == 0u) {
        float t = 0.0f;
        for (unsigned int w = 0u; w < 8u; ++w) t += warp_sum[w];
        warp_sum[0] = rsqrtf(t / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = warp_sum[0];
    float* dst = out_lat + (size_t)g * head_dim;
    for (unsigned int i = tid; i < head_dim; i += 256u) {
        dst[i] = smem_p[i] * inv * norm_w[i];
    }
}

// Updates trailing partial compressor state after `ds_compressor_pool_batch` (`ratio > 1 && rem_end > 0`).
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_compressor_update_state_batch(
    const float* __restrict__ kv_in,
    const float* __restrict__ score_in,
    float* __restrict__ kv_state,
    float* __restrict__ score_state,
    unsigned int ratio,
    unsigned int head_dim,
    unsigned int rem0,
    unsigned int n_pooled,
    unsigned int rem_end
) {
    unsigned int tid = threadIdx.x;
    for (unsigned int s = 0u; s < rem_end; ++s) {
        unsigned int u = n_pooled * ratio + s;
        if (u >= rem0) {
            unsigned int t = u - rem0;
            for (unsigned int i = tid; i < head_dim; i += 256u) {
                kv_state[(size_t)s * head_dim + i] = kv_in[(size_t)t * head_dim + i];
                score_state[(size_t)s * head_dim + i] = score_in[(size_t)t * head_dim + i];
            }
        }
    }
}

// Strided-position interleaved RoPE (`pos = fpos0 + blockIdx.y * stride`) for batched compressed latents.
// Grid: `(n_heads, batch, 1)`, Block: `(rope_dim / 2, 1, 1)`.
extern "C" __global__ void ds_rope_strided_batch(
    float* __restrict__ x,
    const float* __restrict__ inv_freqs,
    unsigned int n_heads,
    unsigned int head_dim,
    unsigned int rope_dim,
    unsigned int fpos0,
    unsigned int stride
) {
    unsigned int h = blockIdx.x;
    unsigned int b = blockIdx.y;
    unsigned int i = threadIdx.x;
    if (h >= n_heads || i >= (rope_dim >> 1)) return;
    float pos = (float)(fpos0 + b * stride);
    float ang = pos * inv_freqs[i];
    float s, c;
    sincosf(ang, &s, &c);
    float* row = x + ((size_t)b * n_heads + h) * head_dim + (head_dim - rope_dim);
    float x0 = row[2u * i];
    float x1 = row[2u * i + 1u];
    row[2u * i]      = x0 * c - x1 * s;
    row[2u * i + 1u] = x0 * s + x1 * c;
}

// Builds flat 32-token (gate+up) and 64-token (down) tile schedules from active expert groups so
// SMEM MoE kernels handle arbitrary routing skew (`cnt = 1..2048`) with zero host sync and no wasted CTAs.
// Grid: `(1, 1, 1)`, Block: `(1, 1, 1)`.
extern "C" __global__ void ds_moe_build_tiles_32_64(
    const unsigned int* __restrict__ grp_expert,
    const unsigned int* __restrict__ grp_start,
    const unsigned int* __restrict__ grp_count,
    const unsigned int* __restrict__ grp_num,
    unsigned int* __restrict__ t32_expert,
    unsigned int* __restrict__ t32_start,
    unsigned int* __restrict__ t32_count,
    unsigned int* __restrict__ t32_num,
    unsigned int* __restrict__ t64_expert,
    unsigned int* __restrict__ t64_start,
    unsigned int* __restrict__ t64_count,
    unsigned int* __restrict__ t64_num
) {
    unsigned int ng = *grp_num;
    unsigned int n32 = 0u;
    unsigned int n64 = 0u;
    for (unsigned int g = 0u; g < ng; ++g) {
        unsigned int le = grp_expert[g];
        unsigned int st = grp_start[g];
        unsigned int cnt = grp_count[g];
        for (unsigned int off = 0u; off < cnt; off += 32u) {
            unsigned int take = (cnt - off < 32u) ? (cnt - off) : 32u;
            t32_expert[n32] = le;
            t32_start[n32] = st + off;
            t32_count[n32] = take;
            n32 += 1u;
        }
        for (unsigned int off = 0u; off < cnt; off += 64u) {
            unsigned int take = (cnt - off < 64u) ? (cnt - off) : 64u;
            t64_expert[n64] = le;
            t64_start[n64] = st + off;
            t64_count[n64] = take;
            n64 += 1u;
        }
    }
    *t32_num = n32;
    *t64_num = n64;
}

// Wave 6 SMEM-tiled `32x64` hardware `mxf8f6f4` MXFP4 x FP8 TC routed MoE gate+up+SwiGLU with
// FUSED in-warp UE8M0 FP8 E4M3 quantization straight into `out_e4m3`/`out_scales` (zero `moe_act` traffic!).
// Requires `hidden % 128 == 0` and `inter % 128 == 0`.
// Grid: `(inter / 64, max_tiles32, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 2) void ds_mxfp4_fp8_tc_gate_up_silu_smem_32x64_pack(
    const unsigned char* const* __restrict__ w1_codes_ptrs,
    const unsigned char* const* __restrict__ w1_scales_ptrs,
    const unsigned char* const* __restrict__ w3_codes_ptrs,
    const unsigned char* const* __restrict__ w3_scales_ptrs,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    const float* __restrict__ chosen_weights,
    const unsigned int* __restrict__ tile_expert,
    const unsigned int* __restrict__ tile_start,
    const unsigned int* __restrict__ tile_count,
    const unsigned int* __restrict__ grp_slots,
    const unsigned int* __restrict__ tile_num,
    unsigned char* __restrict__ out_e4m3,
    unsigned char* __restrict__ out_scales,
    unsigned int inter,
    unsigned int hidden,
    unsigned int top_k,
    float limit
) {
    unsigned int t_idx = blockIdx.y;
    if (t_idx >= *tile_num) return;
    unsigned int cnt = tile_count[t_idx];
    unsigned int start = tile_start[t_idx];
    unsigned int le = tile_expert[t_idx];
    unsigned int n_base = blockIdx.x * 64u;
    if (n_base >= inter) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t_col = lane & 3u;
    unsigned int k_off = t_col << 3;
    unsigned int n_warp = n_base + (warp >> 1) * 32u;
    unsigned int m_warp = (warp & 1u) * 16u;

    __shared__ unsigned char smW1[64][64];
    __shared__ unsigned char smW3[64][64];
    __shared__ unsigned char smW1S[64][4];
    __shared__ unsigned char smW3S[64][4];
    __shared__ __align__(16) unsigned char smX[32][128];
    __shared__ unsigned char smXS[32][4];
    __shared__ unsigned int smTok[32];
    __shared__ unsigned int smSlot[32];

    if (tid < 32u) {
        if (tid < cnt) {
            unsigned int pk = grp_slots[start + tid];
            smTok[tid] = pk >> 8;
            smSlot[tid] = pk & 0xffu;
        } else {
            smTok[tid] = 0xffffffffu;
            smSlot[tid] = 0u;
        }
    }
    __syncthreads();

    const unsigned char* w1c = w1_codes_ptrs[le];
    const unsigned char* w1s = w1_scales_ptrs[le];
    const unsigned char* w3c = w3_codes_ptrs[le];
    const unsigned char* w3s = w3_scales_ptrs[le];
    unsigned int half_h = hidden >> 1;
    unsigned int scale_cols = hidden >> 5;

    float cg[2][2][4];
    float cu[2][2][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            cg[ni][mi][0] = cg[ni][mi][1] = cg[ni][mi][2] = cg[ni][mi][3] =
            cu[ni][mi][0] = cu[ni][mi][1] = cu[ni][mi][2] = cu[ni][mi][3] = 0.0f;

    for (unsigned int k = 0u; k < hidden; k += 128u) {
        unsigned int kh = k >> 1;
        unsigned int ks = k >> 5;

        #pragma unroll
        for (unsigned int it = 0u; it < 2u; ++it) {
            unsigned int idx = tid + it * 128u;
            unsigned int row = idx >> 2;
            unsigned int c16 = (idx & 3u) << 4;
            unsigned int gr = n_base + row;
            *reinterpret_cast<uint4*>(&smW1[row][c16]) = __ldg(reinterpret_cast<const uint4*>(w1c + (size_t)gr * half_h + kh + c16));
            *reinterpret_cast<uint4*>(&smW3[row][c16]) = __ldg(reinterpret_cast<const uint4*>(w3c + (size_t)gr * half_h + kh + c16));
        }
        if (tid < 64u) {
            unsigned int gr = n_base + tid;
            *reinterpret_cast<unsigned int*>(&smW1S[tid][0]) = __ldg(reinterpret_cast<const unsigned int*>(w1s + (size_t)gr * scale_cols + ks));
            *reinterpret_cast<unsigned int*>(&smW3S[tid][0]) = __ldg(reinterpret_cast<const unsigned int*>(w3s + (size_t)gr * scale_cols + ks));
        }
        #pragma unroll
        for (unsigned int it = 0u; it < 2u; ++it) {
            unsigned int idx = tid + it * 128u;
            unsigned int row = idx >> 3;
            unsigned int c16 = (idx & 7u) << 4;
            unsigned int tok = smTok[row];
            uint4 xv = (tok != 0xffffffffu)
                ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)tok * hidden + k + c16))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smX[row][c16]) = xv;
        }
        if (tid < 32u) {
            unsigned int tok = smTok[tid];
            *reinterpret_cast<unsigned int*>(&smXS[tid][0]) = (tok != 0xffffffffu)
                ? ds_pack4_f32_scales_to_ue8m0(__ldg(reinterpret_cast<const float4*>(x_scales + (size_t)tok * scale_cols + ks)))
                : 0x7f7f7f7fu;
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int kb = 0u; kb < 4u; ++kb) {
            unsigned int bk_b = kb << 5;
            unsigned int bk_h = kb << 4;
            unsigned int b0[2], b1[2], sfb[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                unsigned int mr = m_warp + (unsigned int)mi * 8u + g;
                const unsigned int* xp = reinterpret_cast<const unsigned int*>(&smX[mr][bk_b + k_off]);
                b0[mi] = xp[0];
                b1[mi] = xp[1];
                sfb[mi] = (unsigned int)smXS[mr][kb];
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                unsigned int r0 = (n_warp - n_base) + (unsigned int)ni * 16u + g;
                unsigned int r1 = r0 + 8u;
                unsigned int kh_off = bk_h + (t_col << 2);
                unsigned int w1_r0 = *reinterpret_cast<const unsigned int*>(&smW1[r0][kh_off]);
                unsigned int w1_r1 = *reinterpret_cast<const unsigned int*>(&smW1[r1][kh_off]);
                unsigned int a1_0 = ds_unpack4_e2m1_mxf8f6f4(w1_r0 & 0xffffu);
                unsigned int a1_1 = ds_unpack4_e2m1_mxf8f6f4(w1_r1 & 0xffffu);
                unsigned int a1_2 = ds_unpack4_e2m1_mxf8f6f4(w1_r0 >> 16);
                unsigned int a1_3 = ds_unpack4_e2m1_mxf8f6f4(w1_r1 >> 16);
                unsigned int sf1 = (t_col & 1u) ? (unsigned int)smW1S[r1][kb] : (unsigned int)smW1S[r0][kb];

                unsigned int w3_r0 = *reinterpret_cast<const unsigned int*>(&smW3[r0][kh_off]);
                unsigned int w3_r1 = *reinterpret_cast<const unsigned int*>(&smW3[r1][kh_off]);
                unsigned int a3_0 = ds_unpack4_e2m1_mxf8f6f4(w3_r0 & 0xffffu);
                unsigned int a3_1 = ds_unpack4_e2m1_mxf8f6f4(w3_r1 & 0xffffu);
                unsigned int a3_2 = ds_unpack4_e2m1_mxf8f6f4(w3_r0 >> 16);
                unsigned int a3_3 = ds_unpack4_e2m1_mxf8f6f4(w3_r1 >> 16);
                unsigned int sf3 = (t_col & 1u) ? (unsigned int)smW3S[r1][kb] : (unsigned int)smW3S[r0][kb];

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ds_mma_mxf4_fp8_m16n8k32(cg[ni][mi][0], cg[ni][mi][1], cg[ni][mi][2], cg[ni][mi][3],
                                             a1_0, a1_1, a1_2, a1_3, b0[mi], b1[mi], sf1, sfb[mi]);
                    ds_mma_mxf4_fp8_m16n8k32(cu[ni][mi][0], cu[ni][mi][1], cu[ni][mi][2], cu[ni][mi][3],
                                             a3_0, a3_1, a3_2, a3_3, b0[mi], b1[mi], sf3, sfb[mi]);
                }
            }
        }
        __syncthreads();
    }

    // Fused in-warp 32-element UE8M0 FP8 E4M3 quantization!
    // Reuse `smX` (4,096 B) as a warp-local staging buffer (`4 warps x 8 tokens x 32 B = 1,024 B`)
    // so every 32-element quantized FP8 block writes out via two 16-byte coalesced `uint4` stores.
    __syncthreads();
    unsigned char* smOut = &smX[0][0] + warp * 256u;
    unsigned int sb_idx = n_warp >> 5;
    unsigned int sb_cols = inter >> 5;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        unsigned int m_base = m_warp + (unsigned int)mi * 8u;
        unsigned int s0 = t_col << 1;
        unsigned int s1 = s0 + 1u;
        unsigned int tok0 = smTok[m_base + s0], slot0 = smSlot[m_base + s0];
        unsigned int tok1 = smTok[m_base + s1], slot1 = smSlot[m_base + s1];
        float wt0 = (tok0 != 0xffffffffu) ? __ldg(&chosen_weights[(size_t)tok0 * top_k + slot0]) : 0.0f;
        float wt1 = (tok1 != 0xffffffffu) ? __ldg(&chosen_weights[(size_t)tok1 * top_k + slot1]) : 0.0f;

        float v00 = ds_swiglu_capped(cg[0][mi][0], cu[0][mi][0], limit) * wt0;
        float v01 = ds_swiglu_capped(cg[0][mi][2], cu[0][mi][2], limit) * wt0;
        float v10 = ds_swiglu_capped(cg[1][mi][0], cu[1][mi][0], limit) * wt0;
        float v11 = ds_swiglu_capped(cg[1][mi][2], cu[1][mi][2], limit) * wt0;
        float amax0 = fmaxf(fmaxf(fabsf(v00), fabsf(v01)), fmaxf(fabsf(v10), fabsf(v11)));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 4));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 8));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 16));
        if (tok0 != 0xffffffffu) {
            float sc0 = ds_ue8m0_ceil_f32(fmaxf(amax0, 1e-4f) / 448.0f);
            unsigned char* dst0 = smOut + s0 * 32u;
            dst0[g]       = ds_f32_to_e4m3_u8(v00 / sc0);
            dst0[g + 8u]  = ds_f32_to_e4m3_u8(v01 / sc0);
            dst0[g + 16u] = ds_f32_to_e4m3_u8(v10 / sc0);
            dst0[g + 24u] = ds_f32_to_e4m3_u8(v11 / sc0);
            if (g == 0u) {
                size_t flat0 = (size_t)tok0 * top_k + slot0;
                out_scales[flat0 * sb_cols + sb_idx] = ds_f32_pow2_to_ue8m0(sc0);
            }
        }

        float u00 = ds_swiglu_capped(cg[0][mi][1], cu[0][mi][1], limit) * wt1;
        float u01 = ds_swiglu_capped(cg[0][mi][3], cu[0][mi][3], limit) * wt1;
        float u10 = ds_swiglu_capped(cg[1][mi][1], cu[1][mi][1], limit) * wt1;
        float u11 = ds_swiglu_capped(cg[1][mi][3], cu[1][mi][3], limit) * wt1;
        float amax1 = fmaxf(fmaxf(fabsf(u00), fabsf(u01)), fmaxf(fabsf(u10), fabsf(u11)));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 4));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 8));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 16));
        if (tok1 != 0xffffffffu) {
            float sc1 = ds_ue8m0_ceil_f32(fmaxf(amax1, 1e-4f) / 448.0f);
            unsigned char* dst1 = smOut + s1 * 32u;
            dst1[g]       = ds_f32_to_e4m3_u8(u00 / sc1);
            dst1[g + 8u]  = ds_f32_to_e4m3_u8(u01 / sc1);
            dst1[g + 16u] = ds_f32_to_e4m3_u8(u10 / sc1);
            dst1[g + 24u] = ds_f32_to_e4m3_u8(u11 / sc1);
            if (g == 0u) {
                size_t flat1 = (size_t)tok1 * top_k + slot1;
                out_scales[flat1 * sb_cols + sb_idx] = ds_f32_pow2_to_ue8m0(sc1);
            }
        }
        __syncwarp();
        if (lane < 16u) {
            unsigned int s = lane >> 1;
            unsigned int q = lane & 1u;
            unsigned int tok = smTok[m_base + s];
            if (tok != 0xffffffffu) {
                size_t flat = (size_t)tok * top_k + smSlot[m_base + s];
                uint4 v16 = *reinterpret_cast<const uint4*>(smOut + s * 32u + q * 16u);
                *reinterpret_cast<uint4*>(out_e4m3 + flat * inter + n_warp + q * 16u) = v16;
            }
        }
        __syncwarp();
    }
}

// Wave 6 SMEM-tiled `64x64` hardware `mxf8f6f4` MXFP4 x FP8 TC routed MoE gate+up+SwiGLU with
// FUSED in-warp UE8M0 FP8 E4M3 quantization straight into `out_e4m3`/`out_scales`.
// Uses 256 threads (2 N-warps x 4 M-warps) to double weight reuse (`w1`/`w3`) on large prefill batches.
// Requires `hidden % 128 == 0` and `inter % 128 == 0`.
// Grid: `(inter / 64, max_tiles64, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2) void ds_mxfp4_fp8_tc_gate_up_silu_smem_64x64_pack(
    const unsigned char* const* __restrict__ w1_codes_ptrs,
    const unsigned char* const* __restrict__ w1_scales_ptrs,
    const unsigned char* const* __restrict__ w3_codes_ptrs,
    const unsigned char* const* __restrict__ w3_scales_ptrs,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    const float* __restrict__ chosen_weights,
    const unsigned int* __restrict__ tile_expert,
    const unsigned int* __restrict__ tile_start,
    const unsigned int* __restrict__ tile_count,
    const unsigned int* __restrict__ grp_slots,
    const unsigned int* __restrict__ tile_num,
    unsigned char* __restrict__ out_e4m3,
    unsigned char* __restrict__ out_scales,
    unsigned int inter,
    unsigned int hidden,
    unsigned int top_k,
    float limit
) {
    unsigned int t_idx = blockIdx.y;
    if (t_idx >= *tile_num) return;
    unsigned int cnt = tile_count[t_idx];
    unsigned int start = tile_start[t_idx];
    unsigned int le = tile_expert[t_idx];
    unsigned int n_base = blockIdx.x * 64u;
    if (n_base >= inter) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t_col = lane & 3u;
    unsigned int k_off = t_col << 3;
    unsigned int n_warp = n_base + (warp >> 2) * 32u;
    unsigned int m_warp = (warp & 3u) * 16u;

    __shared__ unsigned char smW1[2][64][80];
    __shared__ unsigned char smW3[2][64][80];
    __shared__ unsigned char smW1S[2][64][4];
    __shared__ unsigned char smW3S[2][64][4];
    __shared__ __align__(16) unsigned char smX[2][64][144];
    __shared__ unsigned char smXS[2][64][4];
    __shared__ unsigned int smTok[64];
    __shared__ unsigned int smSlot[64];

    if (tid < 64u) {
        if (tid < cnt) {
            unsigned int pk = grp_slots[start + tid];
            smTok[tid] = pk >> 8;
            smSlot[tid] = pk & 0xffu;
        } else {
            smTok[tid] = 0xffffffffu;
            smSlot[tid] = 0u;
        }
    }
    __syncthreads();

    const unsigned char* w1c = w1_codes_ptrs[le];
    const unsigned char* w1s = w1_scales_ptrs[le];
    const unsigned char* w3c = w3_codes_ptrs[le];
    const unsigned char* w3s = w3_scales_ptrs[le];
    unsigned int half_h = hidden >> 1;
    unsigned int scale_cols = hidden >> 5;

    float cg[2][2][4];
    float cu[2][2][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            cg[ni][mi][0] = cg[ni][mi][1] = cg[ni][mi][2] = cg[ni][mi][3] =
            cu[ni][mi][0] = cu[ni][mi][1] = cu[ni][mi][2] = cu[ni][mi][3] = 0.0f;

    unsigned int w_row = tid >> 2;
    unsigned int w_c16 = (tid & 3u) << 4;
    unsigned int w_gr = n_base + w_row;
    unsigned int x_row0 = tid >> 3;
    unsigned int x_row1 = (tid + 256u) >> 3;
    unsigned int x_c16 = (tid & 7u) << 4;
    unsigned int x_tok0 = smTok[x_row0];
    unsigned int x_tok1 = smTok[x_row1];
    unsigned int s_tok = (tid < 64u) ? smTok[tid] : 0xffffffffu;

    if (hidden > 0u) {
        *reinterpret_cast<uint4*>(&smW1[0][w_row][w_c16]) = __ldg(reinterpret_cast<const uint4*>(w1c + (size_t)w_gr * half_h + w_c16));
        *reinterpret_cast<uint4*>(&smW3[0][w_row][w_c16]) = __ldg(reinterpret_cast<const uint4*>(w3c + (size_t)w_gr * half_h + w_c16));
        if (tid < 64u) {
            unsigned int gr = n_base + tid;
            *reinterpret_cast<unsigned int*>(&smW1S[0][tid][0]) = __ldg(reinterpret_cast<const unsigned int*>(w1s + (size_t)gr * scale_cols));
            *reinterpret_cast<unsigned int*>(&smW3S[0][tid][0]) = __ldg(reinterpret_cast<const unsigned int*>(w3s + (size_t)gr * scale_cols));
            *reinterpret_cast<unsigned int*>(&smXS[0][tid][0]) = (s_tok != 0xffffffffu)
                ? ds_pack4_f32_scales_to_ue8m0(__ldg(reinterpret_cast<const float4*>(x_scales + (size_t)s_tok * scale_cols)))
                : 0x7f7f7f7fu;
        }
        *reinterpret_cast<uint4*>(&smX[0][x_row0][x_c16]) = (x_tok0 != 0xffffffffu)
            ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)x_tok0 * hidden + x_c16))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smX[0][x_row1][x_c16]) = (x_tok1 != 0xffffffffu)
            ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)x_tok1 * hidden + x_c16))
            : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
    }

    unsigned int cur = 0u;
    for (unsigned int k = 0u; k < hidden; k += 128u) {
        unsigned int nxt = cur ^ 1u;
        bool has_next = (k + 128u) < hidden;
        uint4 p_w1, p_w3, p_x0, p_x1;
        unsigned int p_w1s = 0x7f7f7f7fu, p_w3s = 0x7f7f7f7fu, p_xs = 0x7f7f7f7fu;
        if (has_next) {
            unsigned int nk = k + 128u;
            unsigned int kh = nk >> 1;
            unsigned int ks = nk >> 5;
            p_w1 = __ldg(reinterpret_cast<const uint4*>(w1c + (size_t)w_gr * half_h + kh + w_c16));
            p_w3 = __ldg(reinterpret_cast<const uint4*>(w3c + (size_t)w_gr * half_h + kh + w_c16));
            if (tid < 64u) {
                unsigned int gr = n_base + tid;
                p_w1s = __ldg(reinterpret_cast<const unsigned int*>(w1s + (size_t)gr * scale_cols + ks));
                p_w3s = __ldg(reinterpret_cast<const unsigned int*>(w3s + (size_t)gr * scale_cols + ks));
                p_xs = (s_tok != 0xffffffffu)
                    ? ds_pack4_f32_scales_to_ue8m0(__ldg(reinterpret_cast<const float4*>(x_scales + (size_t)s_tok * scale_cols + ks)))
                    : 0x7f7f7f7fu;
            }
            p_x0 = (x_tok0 != 0xffffffffu)
                ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)x_tok0 * hidden + nk + x_c16))
                : make_uint4(0u, 0u, 0u, 0u);
            p_x1 = (x_tok1 != 0xffffffffu)
                ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)x_tok1 * hidden + nk + x_c16))
                : make_uint4(0u, 0u, 0u, 0u);
        }

        #pragma unroll
        for (unsigned int kb = 0u; kb < 4u; ++kb) {
            unsigned int bk_b = kb << 5;
            unsigned int bk_h = kb << 4;
            unsigned int b0[2], b1[2], sfb[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                unsigned int mr = m_warp + (unsigned int)mi * 8u + g;
                uint2 xv = *reinterpret_cast<const uint2*>(&smX[cur][mr][bk_b + k_off]);
                b0[mi] = xv.x;
                b1[mi] = xv.y;
                sfb[mi] = (unsigned int)smXS[cur][mr][kb];
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                unsigned int r0 = (n_warp - n_base) + (unsigned int)ni * 16u + g;
                unsigned int r1 = r0 + 8u;
                unsigned int kh_off = bk_h + (t_col << 2);
                unsigned int w1_r0 = *reinterpret_cast<const unsigned int*>(&smW1[cur][r0][kh_off]);
                unsigned int w1_r1 = *reinterpret_cast<const unsigned int*>(&smW1[cur][r1][kh_off]);
                unsigned int a1_0 = ds_unpack4_e2m1_mxf8f6f4(w1_r0 & 0xffffu);
                unsigned int a1_1 = ds_unpack4_e2m1_mxf8f6f4(w1_r1 & 0xffffu);
                unsigned int a1_2 = ds_unpack4_e2m1_mxf8f6f4(w1_r0 >> 16);
                unsigned int a1_3 = ds_unpack4_e2m1_mxf8f6f4(w1_r1 >> 16);
                unsigned int sf1 = (t_col & 1u) ? (unsigned int)smW1S[cur][r1][kb] : (unsigned int)smW1S[cur][r0][kb];

                unsigned int w3_r0 = *reinterpret_cast<const unsigned int*>(&smW3[cur][r0][kh_off]);
                unsigned int w3_r1 = *reinterpret_cast<const unsigned int*>(&smW3[cur][r1][kh_off]);
                unsigned int a3_0 = ds_unpack4_e2m1_mxf8f6f4(w3_r0 & 0xffffu);
                unsigned int a3_1 = ds_unpack4_e2m1_mxf8f6f4(w3_r1 & 0xffffu);
                unsigned int a3_2 = ds_unpack4_e2m1_mxf8f6f4(w3_r0 >> 16);
                unsigned int a3_3 = ds_unpack4_e2m1_mxf8f6f4(w3_r1 >> 16);
                unsigned int sf3 = (t_col & 1u) ? (unsigned int)smW3S[cur][r1][kb] : (unsigned int)smW3S[cur][r0][kb];

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ds_mma_mxf4_fp8_m16n8k32(cg[ni][mi][0], cg[ni][mi][1], cg[ni][mi][2], cg[ni][mi][3],
                                             a1_0, a1_1, a1_2, a1_3, b0[mi], b1[mi], sf1, sfb[mi]);
                    ds_mma_mxf4_fp8_m16n8k32(cu[ni][mi][0], cu[ni][mi][1], cu[ni][mi][2], cu[ni][mi][3],
                                             a3_0, a3_1, a3_2, a3_3, b0[mi], b1[mi], sf3, sfb[mi]);
                }
            }
        }
        if (has_next) {
            *reinterpret_cast<uint4*>(&smW1[nxt][w_row][w_c16]) = p_w1;
            *reinterpret_cast<uint4*>(&smW3[nxt][w_row][w_c16]) = p_w3;
            if (tid < 64u) {
                *reinterpret_cast<unsigned int*>(&smW1S[nxt][tid][0]) = p_w1s;
                *reinterpret_cast<unsigned int*>(&smW3S[nxt][tid][0]) = p_w3s;
                *reinterpret_cast<unsigned int*>(&smXS[nxt][tid][0]) = p_xs;
            }
            *reinterpret_cast<uint4*>(&smX[nxt][x_row0][x_c16]) = p_x0;
            *reinterpret_cast<uint4*>(&smX[nxt][x_row1][x_c16]) = p_x1;
            __syncthreads();
            cur = nxt;
        }
    }

    // Reuse `smX` (18,432 B) as a warp-local staging buffer (`8 warps x 8 tokens x 32 B = 2,048 B`)
    // so every 32-element quantized FP8 block writes out via two 16-byte coalesced `uint4` stores.
    __syncthreads();
    unsigned char* smOut = &smX[0][0][0] + warp * 256u;
    unsigned int sb_idx = n_warp >> 5;
    unsigned int sb_cols = inter >> 5;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        unsigned int m_base = m_warp + (unsigned int)mi * 8u;
        unsigned int s0 = t_col << 1;
        unsigned int s1 = s0 + 1u;
        unsigned int tok0 = smTok[m_base + s0], slot0 = smSlot[m_base + s0];
        unsigned int tok1 = smTok[m_base + s1], slot1 = smSlot[m_base + s1];
        float wt0 = (tok0 != 0xffffffffu) ? __ldg(&chosen_weights[(size_t)tok0 * top_k + slot0]) : 0.0f;
        float wt1 = (tok1 != 0xffffffffu) ? __ldg(&chosen_weights[(size_t)tok1 * top_k + slot1]) : 0.0f;

        float v00 = ds_swiglu_capped(cg[0][mi][0], cu[0][mi][0], limit) * wt0;
        float v01 = ds_swiglu_capped(cg[0][mi][2], cu[0][mi][2], limit) * wt0;
        float v10 = ds_swiglu_capped(cg[1][mi][0], cu[1][mi][0], limit) * wt0;
        float v11 = ds_swiglu_capped(cg[1][mi][2], cu[1][mi][2], limit) * wt0;
        float amax0 = fmaxf(fmaxf(fabsf(v00), fabsf(v01)), fmaxf(fabsf(v10), fabsf(v11)));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 4));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 8));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 16));
        if (tok0 != 0xffffffffu) {
            float sc0 = ds_ue8m0_ceil_f32(fmaxf(amax0, 1e-4f) / 448.0f);
            unsigned char* dst0 = smOut + s0 * 32u;
            dst0[g]       = ds_f32_to_e4m3_u8(v00 / sc0);
            dst0[g + 8u]  = ds_f32_to_e4m3_u8(v01 / sc0);
            dst0[g + 16u] = ds_f32_to_e4m3_u8(v10 / sc0);
            dst0[g + 24u] = ds_f32_to_e4m3_u8(v11 / sc0);
            if (g == 0u) {
                size_t flat0 = (size_t)tok0 * top_k + slot0;
                out_scales[flat0 * sb_cols + sb_idx] = ds_f32_pow2_to_ue8m0(sc0);
            }
        }

        float u00 = ds_swiglu_capped(cg[0][mi][1], cu[0][mi][1], limit) * wt1;
        float u01 = ds_swiglu_capped(cg[0][mi][3], cu[0][mi][3], limit) * wt1;
        float u10 = ds_swiglu_capped(cg[1][mi][1], cu[1][mi][1], limit) * wt1;
        float u11 = ds_swiglu_capped(cg[1][mi][3], cu[1][mi][3], limit) * wt1;
        float amax1 = fmaxf(fmaxf(fabsf(u00), fabsf(u01)), fmaxf(fabsf(u10), fabsf(u11)));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 4));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 8));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 16));
        if (tok1 != 0xffffffffu) {
            float sc1 = ds_ue8m0_ceil_f32(fmaxf(amax1, 1e-4f) / 448.0f);
            unsigned char* dst1 = smOut + s1 * 32u;
            dst1[g]       = ds_f32_to_e4m3_u8(u00 / sc1);
            dst1[g + 8u]  = ds_f32_to_e4m3_u8(u01 / sc1);
            dst1[g + 16u] = ds_f32_to_e4m3_u8(u10 / sc1);
            dst1[g + 24u] = ds_f32_to_e4m3_u8(u11 / sc1);
            if (g == 0u) {
                size_t flat1 = (size_t)tok1 * top_k + slot1;
                out_scales[flat1 * sb_cols + sb_idx] = ds_f32_pow2_to_ue8m0(sc1);
            }
        }
        __syncwarp();
        if (lane < 16u) {
            unsigned int s = lane >> 1;
            unsigned int q = lane & 1u;
            unsigned int tok = smTok[m_base + s];
            if (tok != 0xffffffffu) {
                size_t flat = (size_t)tok * top_k + smSlot[m_base + s];
                uint4 v16 = *reinterpret_cast<const uint4*>(smOut + s * 32u + q * 16u);
                *reinterpret_cast<uint4*>(out_e4m3 + flat * inter + n_warp + q * 16u) = v16;
            }
        }
        __syncwarp();
    }
}

// Wave 6 SMEM-tiled `64x64` hardware `mxf8f6f4` MXFP4 x FP8 TC routed MoE down-projection
// accumulating directly into zeroed `moe_out` via `atomicAdd` (eliminates `moe_partials` buffer + sum kernel!).
// Requires `hidden % 128 == 0` and `inter % 128 == 0`.
// Grid: `(hidden / 64, max_tiles64, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 2) void ds_mxfp4_fp8_tc_down_smem_64x64_atomic(
    const unsigned char* const* __restrict__ w2_codes_ptrs,
    const unsigned char* const* __restrict__ w2_scales_ptrs,
    const unsigned char* __restrict__ act_e4m3,
    const unsigned char* __restrict__ act_scales,
    const unsigned int* __restrict__ tile_expert,
    const unsigned int* __restrict__ tile_start,
    const unsigned int* __restrict__ tile_count,
    const unsigned int* __restrict__ grp_slots,
    const unsigned int* __restrict__ tile_num,
    float* __restrict__ moe_out,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k
) {
    unsigned int t_idx = blockIdx.y;
    if (t_idx >= *tile_num) return;
    unsigned int cnt = tile_count[t_idx];
    unsigned int start = tile_start[t_idx];
    unsigned int le = tile_expert[t_idx];
    unsigned int n_base = blockIdx.x * 64u;
    if (n_base >= hidden) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t_col = lane & 3u;
    unsigned int k_off = t_col << 3;
    unsigned int n_warp = n_base + (warp >> 1) * 32u;
    unsigned int m_warp = (warp & 1u) * 32u;

    __shared__ unsigned char smW[2][64][80];
    __shared__ unsigned char smWS[2][64][4];
    __shared__ __align__(16) unsigned char smX[2][64][144];
    __shared__ unsigned char smXS[2][64][4];
    __shared__ unsigned int smTok[64];
    __shared__ unsigned int smSlot[64];

    if (tid < 64u) {
        if (tid < cnt) {
            unsigned int pk = grp_slots[start + tid];
            smTok[tid] = pk >> 8;
            smSlot[tid] = pk & 0xffu;
        } else {
            smTok[tid] = 0xffffffffu;
            smSlot[tid] = 0u;
        }
    }
    __syncthreads();

    const unsigned char* w2c = w2_codes_ptrs[le];
    const unsigned char* w2s = w2_scales_ptrs[le];
    unsigned int half_i = inter >> 1;
    unsigned int scale_cols = inter >> 5;

    float c[2][4][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            c[ni][mi][0] = c[ni][mi][1] = c[ni][mi][2] = c[ni][mi][3] = 0.0f;

    unsigned int w_r0 = tid >> 2;
    unsigned int w_r1 = (tid + 128u) >> 2;
    unsigned int w_c16 = (tid & 3u) << 4;
    unsigned int x_c16 = (tid & 7u) << 4;
    unsigned int x_rows[4];
    size_t x_flat[4];
    bool x_valid[4];
    #pragma unroll
    for (unsigned int it = 0u; it < 4u; ++it) {
        unsigned int row = (tid + it * 128u) >> 3;
        x_rows[it] = row;
        unsigned int tok = smTok[row];
        x_valid[it] = (tok != 0xffffffffu);
        x_flat[it] = x_valid[it] ? ((size_t)tok * top_k + smSlot[row]) : 0u;
    }
    unsigned int s_tok = (tid < 64u) ? smTok[tid] : 0xffffffffu;
    size_t s_flat = (s_tok != 0xffffffffu) ? ((size_t)s_tok * top_k + smSlot[tid]) : 0u;

    if (inter > 0u) {
        *reinterpret_cast<uint4*>(&smW[0][w_r0][w_c16]) = __ldg(reinterpret_cast<const uint4*>(w2c + (size_t)(n_base + w_r0) * half_i + w_c16));
        *reinterpret_cast<uint4*>(&smW[0][w_r1][w_c16]) = __ldg(reinterpret_cast<const uint4*>(w2c + (size_t)(n_base + w_r1) * half_i + w_c16));
        if (tid < 64u) {
            *reinterpret_cast<unsigned int*>(&smWS[0][tid][0]) = __ldg(reinterpret_cast<const unsigned int*>(w2s + (size_t)(n_base + tid) * scale_cols));
            *reinterpret_cast<unsigned int*>(&smXS[0][tid][0]) = (s_tok != 0xffffffffu)
                ? __ldg(reinterpret_cast<const unsigned int*>(act_scales + s_flat * scale_cols))
                : 0x7f7f7f7fu;
        }
        #pragma unroll
        for (unsigned int it = 0u; it < 4u; ++it) {
            *reinterpret_cast<uint4*>(&smX[0][x_rows[it]][x_c16]) = x_valid[it]
                ? __ldg(reinterpret_cast<const uint4*>(act_e4m3 + x_flat[it] * inter + x_c16))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
    }

    unsigned int cur = 0u;
    for (unsigned int k = 0u; k < inter; k += 128u) {
        unsigned int nxt = cur ^ 1u;
        bool has_next = (k + 128u) < inter;
        uint4 p_w0, p_w1, p_x[4];
        unsigned int p_ws = 0x7f7f7f7fu, p_xs = 0x7f7f7f7fu;
        if (has_next) {
            unsigned int nk = k + 128u;
            unsigned int kh = nk >> 1;
            unsigned int ks = nk >> 5;
            p_w0 = __ldg(reinterpret_cast<const uint4*>(w2c + (size_t)(n_base + w_r0) * half_i + kh + w_c16));
            p_w1 = __ldg(reinterpret_cast<const uint4*>(w2c + (size_t)(n_base + w_r1) * half_i + kh + w_c16));
            if (tid < 64u) {
                p_ws = __ldg(reinterpret_cast<const unsigned int*>(w2s + (size_t)(n_base + tid) * scale_cols + ks));
                p_xs = (s_tok != 0xffffffffu)
                    ? __ldg(reinterpret_cast<const unsigned int*>(act_scales + s_flat * scale_cols + ks))
                    : 0x7f7f7f7fu;
            }
            #pragma unroll
            for (unsigned int it = 0u; it < 4u; ++it) {
                p_x[it] = x_valid[it]
                    ? __ldg(reinterpret_cast<const uint4*>(act_e4m3 + x_flat[it] * inter + nk + x_c16))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (unsigned int kb = 0u; kb < 4u; ++kb) {
            unsigned int bk_b = kb << 5;
            unsigned int bk_h = kb << 4;
            unsigned int b0[4], b1[4], sfb[4];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                unsigned int mr = m_warp + (unsigned int)mi * 8u + g;
                uint2 xv = *reinterpret_cast<const uint2*>(&smX[cur][mr][bk_b + k_off]);
                b0[mi] = xv.x;
                b1[mi] = xv.y;
                sfb[mi] = (unsigned int)smXS[cur][mr][kb];
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                unsigned int r0 = (n_warp - n_base) + (unsigned int)ni * 16u + g;
                unsigned int r1 = r0 + 8u;
                unsigned int kh_off = bk_h + (t_col << 2);
                unsigned int wr0 = *reinterpret_cast<const unsigned int*>(&smW[cur][r0][kh_off]);
                unsigned int wr1 = *reinterpret_cast<const unsigned int*>(&smW[cur][r1][kh_off]);
                unsigned int a0 = ds_unpack4_e2m1_mxf8f6f4(wr0 & 0xffffu);
                unsigned int a1 = ds_unpack4_e2m1_mxf8f6f4(wr1 & 0xffffu);
                unsigned int a2 = ds_unpack4_e2m1_mxf8f6f4(wr0 >> 16);
                unsigned int a3 = ds_unpack4_e2m1_mxf8f6f4(wr1 >> 16);
                unsigned int sf = (t_col & 1u) ? (unsigned int)smWS[cur][r1][kb] : (unsigned int)smWS[cur][r0][kb];
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    ds_mma_mxf4_fp8_m16n8k32(c[ni][mi][0], c[ni][mi][1], c[ni][mi][2], c[ni][mi][3],
                                             a0, a1, a2, a3, b0[mi], b1[mi], sf, sfb[mi]);
                }
            }
        }
        if (has_next) {
            *reinterpret_cast<uint4*>(&smW[nxt][w_r0][w_c16]) = p_w0;
            *reinterpret_cast<uint4*>(&smW[nxt][w_r1][w_c16]) = p_w1;
            if (tid < 64u) {
                *reinterpret_cast<unsigned int*>(&smWS[nxt][tid][0]) = p_ws;
                *reinterpret_cast<unsigned int*>(&smXS[nxt][tid][0]) = p_xs;
            }
            #pragma unroll
            for (unsigned int it = 0u; it < 4u; ++it) {
                *reinterpret_cast<uint4*>(&smX[nxt][x_rows[it]][x_c16]) = p_x[it];
            }
            __syncthreads();
            cur = nxt;
        }
    }

    // Reuse `smX` (18,432 B) as a warp-local float staging buffer (`4 warps x 8 tokens x 33 floats = 4,224 B`)
    // so every warp issues 1 coalesced 128-byte `atomicAdd` transaction per token instead of 4 scattered lines.
    __syncthreads();
    float* smOut = reinterpret_cast<float*>(&smX[0][0][0]) + warp * (8u * 33u);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        unsigned int m_base = m_warp + (unsigned int)mi * 8u;
        unsigned int s0 = t_col << 1;
        unsigned int s1 = s0 + 1u;
        smOut[s0 * 33u + g]       = c[0][mi][0];
        smOut[s0 * 33u + g + 8u]  = c[0][mi][2];
        smOut[s0 * 33u + g + 16u] = c[1][mi][0];
        smOut[s0 * 33u + g + 24u] = c[1][mi][2];
        smOut[s1 * 33u + g]       = c[0][mi][1];
        smOut[s1 * 33u + g + 8u]  = c[0][mi][3];
        smOut[s1 * 33u + g + 16u] = c[1][mi][1];
        smOut[s1 * 33u + g + 24u] = c[1][mi][3];
        __syncwarp();
        #pragma unroll
        for (unsigned int s = 0u; s < 8u; ++s) {
            unsigned int tok = smTok[m_base + s];
            if (tok != 0xffffffffu) {
                atomicAdd(&moe_out[(size_t)tok * hidden + n_warp + lane], smOut[s * 33u + lane]);
            }
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void ds_ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr
) {
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ds_ldmatrix_x2(
    unsigned int& r0, unsigned int& r1, const void* smem_ptr
) {
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ds_ldmatrix_x2_trans(
    unsigned int& r0, unsigned int& r1, const void* smem_ptr
) {
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

// 24-head single-KV-load BF16 Tensor Core Sparse FlashMQA (`head_dim == 512`, `n_heads <= 24`,
// `num_splits == 1`) with bank-conflict-free `smQ[24][520]`, `ldmatrix` Q/K/P/V.trans loads,
// and warp-parallel 256-thread online softmax (`45.6 KiB` static SMEM, 2 CTAs/SM).
// Grid: `(1, 1, batch)`, Block: `(256, 1, 1)`.
template <bool FP4_COMP_KV>
__device__ __forceinline__ void ds_sparse_flash_mqa_tc_d512_24h_impl(
    const float* __restrict__ q,
    const float* __restrict__ win_kv,
    const float* __restrict__ batch_kv,
    const void* __restrict__ comp_kv_raw,
    const float* __restrict__ attn_sink,
    const int* __restrict__ all_idxs,
    float* __restrict__ out,
    unsigned int n_heads,
    unsigned int win_size,
    unsigned int batch_kv_len,
    unsigned int all_idxs_stride,
    unsigned int n_slots,
    float inv_sqrt_d
) {
    constexpr unsigned int D = 512u;
    constexpr unsigned int Q_STRIDE = 520u;
    constexpr unsigned int KV_STRIDE = 520u;
    __shared__ __align__(16) unsigned short smQ[24][Q_STRIDE];
    __shared__ __align__(16) unsigned short smKV[16][KV_STRIDE];
    __shared__ float smScorePart[2][24][16];
    __shared__ __align__(16) unsigned short smP[24][16];
    __shared__ float smAlpha[24];
    __shared__ int smValid[16];
    __shared__ float smM[24];
    __shared__ float smL[24];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;

    unsigned int tok = blockIdx.z;
    const float* q_tok = q + (size_t)tok * n_heads * D;

    for (unsigned int idx = tid * 4u; idx < 24u * D; idx += 256u * 4u) {
        unsigned int h = idx >> 9;
        unsigned int d = idx & 511u;
        if (h < n_heads) {
            float4 v = __ldg(reinterpret_cast<const float4*>(q_tok + (size_t)h * D + d));
            unsigned int p0 = (unsigned int)ds_f32_to_bf16_rne(v.x) | ((unsigned int)ds_f32_to_bf16_rne(v.y) << 16);
            unsigned int p1 = (unsigned int)ds_f32_to_bf16_rne(v.z) | ((unsigned int)ds_f32_to_bf16_rne(v.w) << 16);
            *reinterpret_cast<uint2*>(&smQ[h][d]) = make_uint2(p0, p1);
        } else {
            *reinterpret_cast<uint2*>(&smQ[h][d]) = make_uint2(0u, 0u);
        }
    }
    if (tid < 24u) {
        smM[tid] = -3.402823466e+38f;
        smL[tid] = 0.0f;
    }
    __syncthreads();

    float o[16][4];
    #pragma unroll
    for (int t = 0; t < 16; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.0f;

    const int* idxs_tok = all_idxs + (size_t)tok * all_idxs_stride;
    unsigned int comp_base = win_size + batch_kv_len;

    unsigned int h_grp = warp >> 2;
    unsigned int lw = warp & 3u;
    unsigned int qk_kv_base = (lw >> 1) * 8u;
    unsigned int qk_d_base  = (lw & 1u) * 256u;
    unsigned int qk_d_half  = (lw & 1u);
    unsigned int r0 = h_grp * 16u + g;
    unsigned int r1 = h_grp * 16u + g + 8u;

    // `ldmatrix` lane coordinates:
    // - Q / P (`.x4`, 16x16): lanes 0..15 -> col 0, lanes 16..31 -> col 8; `h_grp==1` clamps rows to 16..23.
    // - K (`.x2`, 8x16): lanes 0..7 -> col 0, lanes 8..15 -> col 8.
    // - V (`.x2.trans`, 16x8): lanes 0..15 -> rows 0..15.
    unsigned int q_ld_r = (h_grp == 0u) ? (lane & 15u) : (16u + (lane & 7u));
    unsigned int q_ld_c = (lane >> 4) << 3;
    unsigned int k_ld_r = qk_kv_base + (lane & 7u);
    unsigned int k_ld_c = ((lane >> 3) & 1u) << 3;
    unsigned int v_ld_r = lane & 15u;
    unsigned int hw = tid >> 4;
    unsigned int sw_j = tid & 15u;

    for (unsigned int tile_base = 0u; tile_base < n_slots; tile_base += 16u) {
        #pragma unroll
        for (unsigned int s_local = 0u; s_local < 2u; ++s_local) {
            unsigned int slot_i = warp * 2u + s_local;
            unsigned int s_idx = tile_base + slot_i;
            int slot = (s_idx < n_slots) ? __ldg(&idxs_tok[s_idx]) : -1;
            if (lane == 0u) smValid[slot_i] = (slot >= 0) ? 1 : 0;
            unsigned short* dst = smKV[slot_i];
            if (slot >= 0) {
                unsigned int us = (unsigned int)slot;
                if (us < comp_base) {
                    const float4* src = reinterpret_cast<const float4*>(
                        (us < win_size) ? (win_kv + (size_t)us * D) : (batch_kv + (size_t)(us - win_size) * D));
                    #pragma unroll
                    for (unsigned int k = 0u; k < 4u; ++k) {
                        unsigned int i = lane + k * 32u;
                        float4 v = __ldg(&src[i]);
                        unsigned int p0 = (__float_as_uint(v.x) >> 16) | (__float_as_uint(v.y) & 0xffff0000u);
                        unsigned int p1 = (__float_as_uint(v.z) >> 16) | (__float_as_uint(v.w) & 0xffff0000u);
                        *reinterpret_cast<uint2*>(dst + i * 4u) = make_uint2(p0, p1);
                    }
                } else {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const unsigned short*>(comp_kv_raw) + (size_t)(us - comp_base) * D);
                    if constexpr (FP4_COMP_KV) {
                        const unsigned char* row_ptr =
                            reinterpret_cast<const unsigned char*>(comp_kv_raw) + (size_t)(us - comp_base) * 288u;
                        ds_decode_nvfp4_e4m3_to_bf16x16(row_ptr, lane, dst);
                    } else {
                        #pragma unroll
                        for (unsigned int k = 0u; k < 2u; ++k) {
                            unsigned int i = lane + k * 32u;
                            *reinterpret_cast<uint4*>(dst + i * 8u) = __ldg(&src[i]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (unsigned int k = 0u; k < 2u; ++k) {
                    unsigned int i = lane + k * 32u;
                    *reinterpret_cast<uint4*>(dst + i * 8u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        bool any_valid = false;
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (smValid[j]) any_valid = true;
        if (!any_valid) { __syncthreads(); continue; }

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (unsigned int d = 0u; d < 256u; d += 16u) {
            unsigned int doff = qk_d_base + d;
            unsigned int a0, a1, a2, a3, b0, b1;
            ds_ldmatrix_x4(a0, a1, a2, a3, &smQ[q_ld_r][doff + q_ld_c]);
            ds_ldmatrix_x2(b0, b1, &smKV[k_ld_r][doff + k_ld_c]);
            ds_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        }
        unsigned int c0 = qk_kv_base + ((lane & 3u) << 1);
        smScorePart[qk_d_half][r0][c0]      = s0;
        smScorePart[qk_d_half][r0][c0 + 1u] = s1;
        if (h_grp == 0u) {
            smScorePart[qk_d_half][r1][c0]      = s2;
            smScorePart[qk_d_half][r1][c0 + 1u] = s3;
        }
        __syncthreads();

        // Warp-parallel online softmax: 16 half-warps (16 lanes/head) cover heads 0..15 in pass 0
        // and warps 0..3 cover heads 16..23 in pass 1 with zero intra-warp divergence.
        int valid_j = smValid[sw_j];
        #pragma unroll
        for (unsigned int pass = 0u; pass < 2u; ++pass) {
            unsigned int h = pass * 16u + hw;
            if (h < 24u) {
                float sc = valid_j ? ((smScorePart[0][h][sw_j] + smScorePart[1][h][sw_j]) * inv_sqrt_d) : -3.402823466e+38f;
                float m_tile = sc;
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 8));
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 4));
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));
                float m_old = smM[h];
                float m_new = fmaxf(m_old, m_tile);
                float w = valid_j ? expf(sc - m_new) : 0.0f;
                smP[h][sw_j] = ds_f32_to_bf16_rne(w);
                float l_tile = w;
                l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 8);
                l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 4);
                l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);
                l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);
                if (sw_j == 0u) {
                    float alpha = (m_old == -3.402823466e+38f) ? 0.0f : expf(m_old - m_new);
                    smM[h] = m_new;
                    smL[h] = smL[h] * alpha + l_tile;
                    smAlpha[h] = alpha;
                }
            }
        }
        __syncthreads();

        float a_r0 = smAlpha[r0];
        float a_r1 = (h_grp == 0u) ? smAlpha[r1] : 0.0f;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            o[t][0] *= a_r0;
            o[t][1] *= a_r0;
            o[t][2] *= a_r1;
            o[t][3] *= a_r1;
        }

        unsigned int pa0, pa1, pa2, pa3;
        ds_ldmatrix_x4(pa0, pa1, pa2, pa3, &smP[q_ld_r][q_ld_c]);
        unsigned int d_warp_base = lw * 128u;
        #pragma unroll
        for (unsigned int t = 0u; t < 16u; ++t) {
            unsigned int vb0, vb1;
            ds_ldmatrix_x2_trans(vb0, vb1, &smKV[v_ld_r][d_warp_base + t * 8u]);
            ds_mma_m16n8k16_bf16(o[t][0], o[t][1], o[t][2], o[t][3], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    unsigned int d0 = lw * 128u + ((lane & 3u) << 1);
    float* out_tok = out + (size_t)tok * n_heads * D;
    float inv_l0 = (r0 < n_heads && smL[r0] > 0.0f)
        ? (1.0f / (smL[r0] + expf(__ldg(&attn_sink[r0]) - smM[r0]))) : 0.0f;
    float inv_l1 = (h_grp == 0u && r1 < n_heads && smL[r1] > 0.0f)
        ? (1.0f / (smL[r1] + expf(__ldg(&attn_sink[r1]) - smM[r1]))) : 0.0f;
    #pragma unroll
    for (unsigned int t = 0u; t < 16u; ++t) {
        unsigned int col = d0 + t * 8u;
        if (r0 < n_heads) {
            out_tok[(size_t)r0 * D + col]      = o[t][0] * inv_l0;
            out_tok[(size_t)r0 * D + col + 1u] = o[t][1] * inv_l0;
        }
        if (h_grp == 0u && r1 < n_heads) {
            out_tok[(size_t)r1 * D + col]      = o[t][2] * inv_l1;
            out_tok[(size_t)r1 * D + col + 1u] = o[t][3] * inv_l1;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ds_sparse_flash_mqa_tc_d512_24h(
    const float* __restrict__ q,
    const float* __restrict__ win_kv,
    const float* __restrict__ batch_kv,
    const unsigned short* __restrict__ comp_kv,
    const float* __restrict__ attn_sink,
    const int* __restrict__ all_idxs,
    float* __restrict__ out,
    unsigned int n_heads,
    unsigned int win_size,
    unsigned int batch_kv_len,
    unsigned int all_idxs_stride,
    unsigned int n_slots,
    float inv_sqrt_d
) {
    ds_sparse_flash_mqa_tc_d512_24h_impl<false>(
        q, win_kv, batch_kv, comp_kv, attn_sink, all_idxs, out,
        n_heads, win_size, batch_kv_len, all_idxs_stride, n_slots, inv_sqrt_d
    );
}

extern "C" __global__ __launch_bounds__(256, 2) void ds_sparse_flash_mqa_tc_d512_24h_fp4(
    const float* __restrict__ q,
    const float* __restrict__ win_kv,
    const float* __restrict__ batch_kv,
    const unsigned char* __restrict__ comp_kv,
    const float* __restrict__ attn_sink,
    const int* __restrict__ all_idxs,
    float* __restrict__ out,
    unsigned int n_heads,
    unsigned int win_size,
    unsigned int batch_kv_len,
    unsigned int all_idxs_stride,
    unsigned int n_slots,
    float inv_sqrt_d
) {
    ds_sparse_flash_mqa_tc_d512_24h_impl<true>(
        q, win_kv, batch_kv, comp_kv, attn_sink, all_idxs, out,
        n_heads, win_size, batch_kv_len, all_idxs_stride, n_slots, inv_sqrt_d
    );
}

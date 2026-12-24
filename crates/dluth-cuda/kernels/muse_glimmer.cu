// Native Blackwell (sm_121a) CUDA kernels for Muse-Glimmer-1.5 dense NVFP4 / BF16 models.
//
// CPU oracle: `dluth_model::muse_glimmer::CpuMuseGlimmerOps` and `dluth_kernels::{cpu, blockfloat}`.
// Every symbol uses the `mg_` prefix so this file compiles cleanly inside `all_kernels.cu`.

#include <cuda_fp16.h>

static __device__ __forceinline__ float mg_bf16_to_f32(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

static __device__ __forceinline__ unsigned short mg_f32_to_bf16(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (unsigned short)(bits >> 16);
}

static __device__ __forceinline__ float mg_warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Native sm_121a hardware E2M1 FP4x8 -> 4x float2 decode.
static __device__ __forceinline__ void mg_decode_e2m1x8(unsigned int word, float2& p0, float2& p1, float2& p2,
                                                        float2& p3) {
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

// Native sm_121a hardware E4M3 -> float decode.
static __device__ __forceinline__ float mg_decode_e4m3(unsigned char code) {
    unsigned short packed = (unsigned short)code;
    unsigned int h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
}

// Native sm_121a hardware E4M3x2 -> float2 decode.
static __device__ __forceinline__ float2 mg_decode_e4m3x2(unsigned char a, unsigned char b) {
    unsigned short packed = (unsigned short)a | ((unsigned short)b << 8);
    unsigned int h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// Native sm_121a hardware E2M1x2 (1 byte -> 2 floats, low nibble first).
static __device__ __forceinline__ float2 mg_decode_e2m1x2(unsigned char b) {
    unsigned int h2;
    unsigned short bs = (unsigned short)b;
    asm("{\n\t"
        ".reg .b8 bb;\n\t"
        "cvt.u8.u16 bb, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, bb;\n\t"
        "}"
        : "=r"(h2)
        : "h"(bs));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

static __device__ __forceinline__ unsigned int mg_pack_bf16x2(float a, float b) {
    return (unsigned int)mg_f32_to_bf16(a) | ((unsigned int)mg_f32_to_bf16(b) << 16);
}

static __device__ __forceinline__ void mg_mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3,
                                                            unsigned int a0, unsigned int a1, unsigned int a2,
                                                            unsigned int a3, unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Decodes `batch` rows of NVFP4 `embed_tokens` into `out[batch, hidden]`, optionally applying
// weightless RMSNorm (`apply_norm != 0`) matching `MuseGlimmerTextNormedEmbedding`.
// Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_embed_nvfp4_norm(const unsigned char* codes, const unsigned char* scales, float scale2,
                                               const unsigned int* token_ids, float* out, unsigned int hidden,
                                               float eps, unsigned int apply_norm) {
    __shared__ float warp_ss[8];
    __shared__ float inv_rms;
    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int tok = token_ids[b];

    const unsigned int* row_codes =
        reinterpret_cast<const unsigned int*>(codes + (size_t)tok * (hidden / 2u));
    const unsigned char* row_scales = scales + (size_t)tok * (hidden / 16u);
    float* dst = out + (size_t)b * hidden;

    unsigned int blocks = hidden / 16u;
    float ss = 0.0f;
    for (unsigned int blk = tid; blk < blocks; blk += 256u) {
        float sc = mg_decode_e4m3(row_scales[blk]);
        float2 p0, p1, p2, p3, p4, p5, p6, p7;
        mg_decode_e2m1x8(row_codes[blk * 2u], p0, p1, p2, p3);
        mg_decode_e2m1x8(row_codes[blk * 2u + 1u], p4, p5, p6, p7);
        float vals[16] = {
            p0.x * sc * scale2, p0.y * sc * scale2, p1.x * sc * scale2, p1.y * sc * scale2,
            p2.x * sc * scale2, p2.y * sc * scale2, p3.x * sc * scale2, p3.y * sc * scale2,
            p4.x * sc * scale2, p4.y * sc * scale2, p5.x * sc * scale2, p5.y * sc * scale2,
            p6.x * sc * scale2, p6.y * sc * scale2, p7.x * sc * scale2, p7.y * sc * scale2,
        };
        float* dptr = dst + blk * 16u;
        for (int j = 0; j < 16; ++j) {
            dptr[j] = vals[j];
            ss += vals[j] * vals[j];
        }
    }
    if (!apply_norm) return;

    ss = mg_warp_sum(ss);
    if (lane == 0u) warp_ss[warp] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_ss[w];
        inv_rms = rsqrtf(total / (float)hidden + eps);
    }
    __syncthreads();
    float s = inv_rms;
    for (unsigned int i = tid; i < hidden; i += 256u) {
        dst[i] *= s;
    }
}

// BF16 counterpart to `mg_embed_nvfp4_norm`.
// Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_embed_bf16_norm(const unsigned short* embed, const unsigned int* token_ids, float* out,
                                              unsigned int hidden, float eps, unsigned int apply_norm) {
    __shared__ float warp_ss[8];
    __shared__ float inv_rms;
    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int tok = token_ids[b];

    const unsigned short* src = embed + (size_t)tok * hidden;
    float* dst = out + (size_t)b * hidden;
    float ss = 0.0f;
    for (unsigned int i = tid; i < hidden; i += 256u) {
        float v = mg_bf16_to_f32(src[i]);
        dst[i] = v;
        ss += v * v;
    }
    if (!apply_norm) return;

    ss = mg_warp_sum(ss);
    if (lane == 0u) warp_ss[warp] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_ss[w];
        inv_rms = rsqrtf(total / (float)hidden + eps);
    }
    __syncthreads();
    float s = inv_rms;
    for (unsigned int i = tid; i < hidden; i += 256u) {
        dst[i] *= s;
    }
}

// Centered (`centered != 0`: `1 + w`) or plain (`centered == 0`: `w`) RMSNorm over `batch` rows.
// Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_rmsnorm(const float* x, const unsigned short* w_bf16, float* out, unsigned int hidden,
                                      float eps, unsigned int centered) {
    __shared__ float warp_ss[8];
    __shared__ float inv_rms;
    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;

    const float* src = x + (size_t)b * hidden;
    float* dst = out + (size_t)b * hidden;
    float ss = 0.0f;
    for (unsigned int i = tid; i < hidden; i += 256u) {
        float v = src[i];
        ss += v * v;
    }
    ss = mg_warp_sum(ss);
    if (lane == 0u) warp_ss[warp] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_ss[w];
        inv_rms = rsqrtf(total / (float)hidden + eps);
    }
    __syncthreads();
    float s = inv_rms;
    float bias = centered ? 1.0f : 0.0f;
    for (unsigned int i = tid; i < hidden; i += 256u) {
        dst[i] = src[i] * s * (bias + mg_bf16_to_f32(w_bf16[i]));
    }
}

// Fused post-sublayer centered RMSNorm + residual add + next sublayer RMSNorm (centered or plain).
// Computes:
//   x_inout[b, i] += delta[b, i] * rsqrt(mean(delta[b]^2) + post_eps) * (1 + post_w[i])
//   out_normed[b, i] = x_inout[b, i] * rsqrt(mean(x_inout[b]^2) + pre_eps) * ((pre_centered ? 1 : 0) + pre_w[i])
// Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_post_norm_res_pre_norm(float* x_inout, const float* delta,
                                                     const unsigned short* post_w, const unsigned short* pre_w,
                                                     float* out_normed, unsigned int hidden, float post_eps,
                                                     float pre_eps, unsigned int pre_centered) {
    __shared__ float warp_ss[8];
    __shared__ float s_post;
    __shared__ float s_pre;
    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;

    float* x = x_inout + (size_t)b * hidden;
    const float* d = delta + (size_t)b * hidden;
    float* out = out_normed + (size_t)b * hidden;

    float ss = 0.0f;
    for (unsigned int i = tid; i < hidden; i += 256u) {
        float v = d[i];
        ss += v * v;
    }
    ss = mg_warp_sum(ss);
    if (lane == 0u) warp_ss[warp] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_ss[w];
        s_post = rsqrtf(total / (float)hidden + post_eps);
    }
    __syncthreads();
    float sp = s_post;

    float ss2 = 0.0f;
    for (unsigned int i = tid; i < hidden; i += 256u) {
        float xn = x[i] + d[i] * sp * (1.0f + mg_bf16_to_f32(post_w[i]));
        x[i] = xn;
        ss2 += xn * xn;
    }
    ss2 = mg_warp_sum(ss2);
    if (lane == 0u) warp_ss[warp] = ss2;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_ss[w];
        s_pre = rsqrtf(total / (float)hidden + pre_eps);
    }
    __syncthreads();
    float spre = s_pre;
    float bias = pre_centered ? 1.0f : 0.0f;
    for (unsigned int i = tid; i < hidden; i += 256u) {
        out[i] = x[i] * spre * (bias + mg_bf16_to_f32(pre_w[i]));
    }
}

// High-bandwidth B=1 W4A16 NVFP4 GEMV using 128-bit (uint4 = 32 weights = 2 blocks) coalesced loads
// and paired sm_121a E4M3x2 scale decodes. Requires `cols % 32 == 0`.
// Grid: (ceil(rows / 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_nvfp4_gemv_b1(const unsigned char* codes, const unsigned char* scales, float scale2,
                                            const float* x, float* y, unsigned int rows, unsigned int cols) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row = blockIdx.x * 8u + warp;
    if (row >= rows) return;

    unsigned int pairs = cols / 32u;
    const uint4* row_codes = reinterpret_cast<const uint4*>(codes + (size_t)row * (cols / 2u));
    const unsigned short* row_scales = reinterpret_cast<const unsigned short*>(scales + (size_t)row * (cols / 16u));

    float acc = 0.0f;
    for (unsigned int p = lane; p < pairs; p += 32u) {
        uint4 c = row_codes[p];
        unsigned short sc2 = row_scales[p];
        float2 sc = mg_decode_e4m3x2((unsigned char)(sc2 & 0xffu), (unsigned char)(sc2 >> 8));
        const float4* xb = reinterpret_cast<const float4*>(x + p * 32u);

        float2 a0, a1, a2, a3, a4, a5, a6, a7;
        mg_decode_e2m1x8(c.x, a0, a1, a2, a3);
        mg_decode_e2m1x8(c.y, a4, a5, a6, a7);
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float p0 = (a0.x * f0.x + a0.y * f0.y + a1.x * f0.z + a1.y * f0.w) +
                   (a2.x * f1.x + a2.y * f1.y + a3.x * f1.z + a3.y * f1.w) +
                   (a4.x * f2.x + a4.y * f2.y + a5.x * f2.z + a5.y * f2.w) +
                   (a6.x * f3.x + a6.y * f3.y + a7.x * f3.z + a7.y * f3.w);

        float2 b0, b1, b2, b3, b4, b5, b6, b7;
        mg_decode_e2m1x8(c.z, b0, b1, b2, b3);
        mg_decode_e2m1x8(c.w, b4, b5, b6, b7);
        float4 f4 = xb[4], f5 = xb[5], f6 = xb[6], f7 = xb[7];
        float p1 = (b0.x * f4.x + b0.y * f4.y + b1.x * f4.z + b1.y * f4.w) +
                   (b2.x * f5.x + b2.y * f5.y + b3.x * f5.z + b3.y * f5.w) +
                   (b4.x * f6.x + b4.y * f6.y + b5.x * f6.z + b5.y * f6.w) +
                   (b6.x * f7.x + b6.y * f7.y + b7.x * f7.z + b7.y * f7.w);

        acc += p0 * sc.x + p1 * sc.y;
    }

    float sum = mg_warp_sum(acc);
    if (lane == 0u) {
        y[row] = sum * scale2;
    }
}

// High-bandwidth B=1 fused NVFP4 gate + up + SwiGLU using 128-bit coalesced loads.
// Requires `hidden % 32 == 0`. Grid: (ceil(inter / 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_nvfp4_gate_up_swiglu_b1(const unsigned char* gate_codes,
                                                      const unsigned char* gate_scales, float gate_scale2,
                                                      const unsigned char* up_codes, const unsigned char* up_scales,
                                                      float up_scale2, const float* x, float* y, unsigned int inter,
                                                      unsigned int hidden) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row = blockIdx.x * 8u + warp;
    if (row >= inter) return;

    unsigned int pairs = hidden / 32u;
    const uint4* g_codes = reinterpret_cast<const uint4*>(gate_codes + (size_t)row * (hidden / 2u));
    const unsigned short* g_scales =
        reinterpret_cast<const unsigned short*>(gate_scales + (size_t)row * (hidden / 16u));
    const uint4* u_codes = reinterpret_cast<const uint4*>(up_codes + (size_t)row * (hidden / 2u));
    const unsigned short* u_scales =
        reinterpret_cast<const unsigned short*>(up_scales + (size_t)row * (hidden / 16u));

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (unsigned int p = lane; p < pairs; p += 32u) {
        const float4* xb = reinterpret_cast<const float4*>(x + p * 32u);
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float4 f4 = xb[4], f5 = xb[5], f6 = xb[6], f7 = xb[7];

        uint4 gc = g_codes[p];
        unsigned short gsc2 = g_scales[p];
        float2 gsc = mg_decode_e4m3x2((unsigned char)(gsc2 & 0xffu), (unsigned char)(gsc2 >> 8));
        float2 a0, a1, a2, a3, a4, a5, a6, a7;
        mg_decode_e2m1x8(gc.x, a0, a1, a2, a3);
        mg_decode_e2m1x8(gc.y, a4, a5, a6, a7);
        float gp0 = (a0.x * f0.x + a0.y * f0.y + a1.x * f0.z + a1.y * f0.w) +
                    (a2.x * f1.x + a2.y * f1.y + a3.x * f1.z + a3.y * f1.w) +
                    (a4.x * f2.x + a4.y * f2.y + a5.x * f2.z + a5.y * f2.w) +
                    (a6.x * f3.x + a6.y * f3.y + a7.x * f3.z + a7.y * f3.w);
        mg_decode_e2m1x8(gc.z, a0, a1, a2, a3);
        mg_decode_e2m1x8(gc.w, a4, a5, a6, a7);
        float gp1 = (a0.x * f4.x + a0.y * f4.y + a1.x * f4.z + a1.y * f4.w) +
                    (a2.x * f5.x + a2.y * f5.y + a3.x * f5.z + a3.y * f5.w) +
                    (a4.x * f6.x + a4.y * f6.y + a5.x * f6.z + a5.y * f6.w) +
                    (a6.x * f7.x + a6.y * f7.y + a7.x * f7.z + a7.y * f7.w);
        g_acc += gp0 * gsc.x + gp1 * gsc.y;

        uint4 uc = u_codes[p];
        unsigned short usc2 = u_scales[p];
        float2 usc = mg_decode_e4m3x2((unsigned char)(usc2 & 0xffu), (unsigned char)(usc2 >> 8));
        mg_decode_e2m1x8(uc.x, a0, a1, a2, a3);
        mg_decode_e2m1x8(uc.y, a4, a5, a6, a7);
        float up0 = (a0.x * f0.x + a0.y * f0.y + a1.x * f0.z + a1.y * f0.w) +
                    (a2.x * f1.x + a2.y * f1.y + a3.x * f1.z + a3.y * f1.w) +
                    (a4.x * f2.x + a4.y * f2.y + a5.x * f2.z + a5.y * f2.w) +
                    (a6.x * f3.x + a6.y * f3.y + a7.x * f3.z + a7.y * f3.w);
        mg_decode_e2m1x8(uc.z, a0, a1, a2, a3);
        mg_decode_e2m1x8(uc.w, a4, a5, a6, a7);
        float up1 = (a0.x * f4.x + a0.y * f4.y + a1.x * f4.z + a1.y * f4.w) +
                    (a2.x * f5.x + a2.y * f5.y + a3.x * f5.z + a3.y * f5.w) +
                    (a4.x * f6.x + a4.y * f6.y + a5.x * f6.z + a5.y * f6.w) +
                    (a6.x * f7.x + a6.y * f7.y + a7.x * f7.z + a7.y * f7.w);
        u_acc += up0 * usc.x + up1 * usc.y;
    }

    float g = mg_warp_sum(g_acc) * gate_scale2;
    float u = mg_warp_sum(u_acc) * up_scale2;
    if (lane == 0u) {
        y[row] = (g / (1.0f + expf(-g))) * u;
    }
}

// Warp-per-row coalesced W4A16 NVFP4 GEMV / small-batch GEMM (up to 8 vectors per grid.y tile).
// Uses native sm_121a `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2`.
// `y[b, r] = scale2 * sum_c dequant_nvfp4(r, c) * x[b, c]`
// Grid: (ceil(rows / 8), ceil(batch / 8), 1), Block: (256, 1, 1).
#define MG_TILE_B 8
extern "C" __global__ void mg_nvfp4_gemm(const unsigned char* codes, const unsigned char* scales, float scale2,
                                         const float* x, float* y, unsigned int rows, unsigned int cols,
                                         unsigned int batch) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row = blockIdx.x * 8u + warp;
    if (row >= rows) return;

    unsigned int b0 = blockIdx.y * MG_TILE_B;
    unsigned int bn = batch - b0;
    if (bn > MG_TILE_B) bn = MG_TILE_B;

    unsigned int blocks = cols / 16u;
    const uint2* row_codes = reinterpret_cast<const uint2*>(codes + (size_t)row * (cols / 2u));
    const unsigned char* row_scales = scales + (size_t)row * blocks;

    float acc[MG_TILE_B];
#pragma unroll
    for (int i = 0; i < MG_TILE_B; ++i) acc[i] = 0.0f;

    for (unsigned int k = lane; k < blocks; k += 32u) {
        uint2 c = row_codes[k];
        float sc = mg_decode_e4m3(row_scales[k]);
        float2 p0, p1, p2, p3, p4, p5, p6, p7;
        mg_decode_e2m1x8(c.x, p0, p1, p2, p3);
        mg_decode_e2m1x8(c.y, p4, p5, p6, p7);

        if (bn == 1u) {
            const float4* xb = reinterpret_cast<const float4*>(x + (size_t)b0 * cols + k * 16u);
            float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
            float partial = (p0.x * f0.x + p0.y * f0.y + p1.x * f0.z + p1.y * f0.w) +
                            (p2.x * f1.x + p2.y * f1.y + p3.x * f1.z + p3.y * f1.w) +
                            (p4.x * f2.x + p4.y * f2.y + p5.x * f2.z + p5.y * f2.w) +
                            (p6.x * f3.x + p6.y * f3.y + p7.x * f3.z + p7.y * f3.w);
            acc[0] += partial * sc;
        } else {
            for (unsigned int b = 0; b < bn; ++b) {
                const float4* xb = reinterpret_cast<const float4*>(x + (size_t)(b0 + b) * cols + k * 16u);
                float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
                float partial = (p0.x * f0.x + p0.y * f0.y + p1.x * f0.z + p1.y * f0.w) +
                                (p2.x * f1.x + p2.y * f1.y + p3.x * f1.z + p3.y * f1.w) +
                                (p4.x * f2.x + p4.y * f2.y + p5.x * f2.z + p5.y * f2.w) +
                                (p6.x * f3.x + p6.y * f3.y + p7.x * f3.z + p7.y * f3.w);
                acc[b] += partial * sc;
            }
        }
    }

    for (unsigned int b = 0; b < bn; ++b) {
        float sum = mg_warp_sum(acc[b]);
        if (lane == 0u) {
            y[(size_t)(b0 + b) * rows + row] = sum * scale2;
        }
    }
}

// Fused NVFP4 MLP gate + up + SwiGLU activation:
// `y[b, r] = silu(gate[r] . x[b]) * (up[r] . x[b])`
// Grid: (ceil(inter / 8), ceil(batch / 8), 1), Block: (256, 1, 1).
extern "C" __global__ void mg_nvfp4_gate_up_swiglu(const unsigned char* gate_codes, const unsigned char* gate_scales,
                                                   float gate_scale2, const unsigned char* up_codes,
                                                   const unsigned char* up_scales, float up_scale2, const float* x,
                                                   float* y, unsigned int inter, unsigned int hidden,
                                                   unsigned int batch) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row = blockIdx.x * 8u + warp;
    if (row >= inter) return;

    unsigned int b0 = blockIdx.y * MG_TILE_B;
    unsigned int bn = batch - b0;
    if (bn > MG_TILE_B) bn = MG_TILE_B;

    unsigned int blocks = hidden / 16u;
    const uint2* g_codes = reinterpret_cast<const uint2*>(gate_codes + (size_t)row * (hidden / 2u));
    const unsigned char* g_scales = gate_scales + (size_t)row * blocks;
    const uint2* u_codes = reinterpret_cast<const uint2*>(up_codes + (size_t)row * (hidden / 2u));
    const unsigned char* u_scales = up_scales + (size_t)row * blocks;

    float g_acc[MG_TILE_B];
    float u_acc[MG_TILE_B];
#pragma unroll
    for (int i = 0; i < MG_TILE_B; ++i) {
        g_acc[i] = 0.0f;
        u_acc[i] = 0.0f;
    }

    for (unsigned int k = lane; k < blocks; k += 32u) {
        uint2 gc = g_codes[k];
        float gsc = mg_decode_e4m3(g_scales[k]);
        float2 g0, g1, g2, g3, g4, g5, g6, g7;
        mg_decode_e2m1x8(gc.x, g0, g1, g2, g3);
        mg_decode_e2m1x8(gc.y, g4, g5, g6, g7);

        uint2 uc = u_codes[k];
        float usc = mg_decode_e4m3(u_scales[k]);
        float2 u0, u1, u2, u3, u4, u5, u6, u7;
        mg_decode_e2m1x8(uc.x, u0, u1, u2, u3);
        mg_decode_e2m1x8(uc.y, u4, u5, u6, u7);

        for (unsigned int b = 0; b < bn; ++b) {
            const float4* xb = reinterpret_cast<const float4*>(x + (size_t)(b0 + b) * hidden + k * 16u);
            float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
            float gp = (g0.x * f0.x + g0.y * f0.y + g1.x * f0.z + g1.y * f0.w) +
                       (g2.x * f1.x + g2.y * f1.y + g3.x * f1.z + g3.y * f1.w) +
                       (g4.x * f2.x + g4.y * f2.y + g5.x * f2.z + g5.y * f2.w) +
                       (g6.x * f3.x + g6.y * f3.y + g7.x * f3.z + g7.y * f3.w);
            float up = (u0.x * f0.x + u0.y * f0.y + u1.x * f0.z + u1.y * f0.w) +
                       (u2.x * f1.x + u2.y * f1.y + u3.x * f1.z + u3.y * f1.w) +
                       (u4.x * f2.x + u4.y * f2.y + u5.x * f2.z + u5.y * f2.w) +
                       (u6.x * f3.x + u6.y * f3.y + u7.x * f3.z + u7.y * f3.w);
            g_acc[b] += gp * gsc;
            u_acc[b] += up * usc;
        }
    }

    for (unsigned int b = 0; b < bn; ++b) {
        float g = mg_warp_sum(g_acc[b]) * gate_scale2;
        float u = mg_warp_sum(u_acc[b]) * up_scale2;
        if (lane == 0u) {
            y[(size_t)(b0 + b) * inter + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// Warp-per-row BF16 GEMV / small-batch GEMM (for unquantized BF16 fixtures/checkpoints).
// Grid: (ceil(rows / 8), ceil(batch / 8), 1), Block: (256, 1, 1).
extern "C" __global__ void mg_bf16_gemm(const unsigned short* w, const float* x, float* y, unsigned int rows,
                                        unsigned int cols, unsigned int batch) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row = blockIdx.x * 8u + warp;
    if (row >= rows) return;

    unsigned int b0 = blockIdx.y * MG_TILE_B;
    unsigned int bn = batch - b0;
    if (bn > MG_TILE_B) bn = MG_TILE_B;

    const unsigned short* wrow = w + (size_t)row * cols;
    float acc[MG_TILE_B];
#pragma unroll
    for (int i = 0; i < MG_TILE_B; ++i) acc[i] = 0.0f;

    for (unsigned int c = lane; c < cols; c += 32u) {
        float wv = mg_bf16_to_f32(wrow[c]);
        for (unsigned int b = 0; b < bn; ++b) {
            acc[b] += wv * x[(size_t)(b0 + b) * cols + c];
        }
    }
    for (unsigned int b = 0; b < bn; ++b) {
        float sum = mg_warp_sum(acc[b]);
        if (lane == 0u) {
            y[(size_t)(b0 + b) * rows + row] = sum;
        }
    }
}

// Fused BF16 MLP gate + up + SwiGLU activation.
// Grid: (ceil(inter / 8), ceil(batch / 8), 1), Block: (256, 1, 1).
extern "C" __global__ void mg_bf16_gate_up_swiglu(const unsigned short* gate_w, const unsigned short* up_w,
                                                  const float* x, float* y, unsigned int inter, unsigned int hidden,
                                                  unsigned int batch) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row = blockIdx.x * 8u + warp;
    if (row >= inter) return;

    unsigned int b0 = blockIdx.y * MG_TILE_B;
    unsigned int bn = batch - b0;
    if (bn > MG_TILE_B) bn = MG_TILE_B;

    const unsigned short* grow = gate_w + (size_t)row * hidden;
    const unsigned short* urow = up_w + (size_t)row * hidden;
    float g_acc[MG_TILE_B];
    float u_acc[MG_TILE_B];
#pragma unroll
    for (int i = 0; i < MG_TILE_B; ++i) {
        g_acc[i] = 0.0f;
        u_acc[i] = 0.0f;
    }

    for (unsigned int c = lane; c < hidden; c += 32u) {
        float gv = mg_bf16_to_f32(grow[c]);
        float uv = mg_bf16_to_f32(urow[c]);
        for (unsigned int b = 0; b < bn; ++b) {
            float xv = x[(size_t)(b0 + b) * hidden + c];
            g_acc[b] += gv * xv;
            u_acc[b] += uv * xv;
        }
    }
    for (unsigned int b = 0; b < bn; ++b) {
        float g = mg_warp_sum(g_acc[b]);
        float u = mg_warp_sum(u_acc[b]);
        if (lane == 0u) {
            y[(size_t)(b0 + b) * inter + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// Fused weightless Q/K RMSNorm (+ qk_scale on Q), optional half-split RoPE (when rope_theta > 0),
// and BF16 K/V ring-buffer write at `slot = (start_pos + b) % kv_cap`.
// Grid: (n_heads + n_kv, batch, 1), Block: (128, 1, 1). Requires `head_dim <= 128` and even.
extern "C" __global__ void mg_qk_norm_rope_kv_write(float* q, const float* k, const float* v, unsigned short* k_ring,
                                                    unsigned short* v_ring, unsigned int n_heads, unsigned int n_kv,
                                                    unsigned int head_dim, float eps, float qk_scale, float rope_theta,
                                                    unsigned int start_pos, unsigned int kv_cap) {
    __shared__ float buf[128];
    __shared__ float warp_ss[4];
    __shared__ float inv_rms;
    unsigned int h_idx = blockIdx.x;
    unsigned int b = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int pos = start_pos + b;
    unsigned int half = head_dim >> 1;

    bool is_q = h_idx < n_heads;
    float val = 0.0f;
    if (tid < head_dim) {
        if (is_q) {
            val = q[((size_t)b * n_heads + h_idx) * head_dim + tid];
        } else {
            unsigned int kvh = h_idx - n_heads;
            val = k[((size_t)b * n_kv + kvh) * head_dim + tid];
        }
    }
    float ss = mg_warp_sum(val * val);
    if (lane == 0u) warp_ss[warp] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = warp_ss[0] + warp_ss[1] + warp_ss[2] + warp_ss[3];
        inv_rms = rsqrtf(total / (float)head_dim + eps);
    }
    __syncthreads();

    if (tid < head_dim) {
        float s = is_q ? (inv_rms * qk_scale) : inv_rms;
        buf[tid] = val * s;
    }
    __syncthreads();

    if (tid < head_dim) {
        float out_v = buf[tid];
        if (rope_theta > 0.0f) {
            unsigned int pair = tid < half ? tid : (tid - half);
            float freq = 1.0f / powf(rope_theta, (float)(2u * pair) / (float)head_dim);
            float sin_a, cos_a;
            __sincosf((float)pos * freq, &sin_a, &cos_a);
            float a = buf[pair];
            float bv = buf[pair + half];
            out_v = (tid < half) ? (a * cos_a - bv * sin_a) : (a * sin_a + bv * cos_a);
        }
        if (is_q) {
            q[((size_t)b * n_heads + h_idx) * head_dim + tid] = out_v;
        } else {
            unsigned int kvh = h_idx - n_heads;
            unsigned int slot = pos % kv_cap;
            size_t kv_off = ((size_t)slot * n_kv + kvh) * head_dim + tid;
            k_ring[kv_off] = mg_f32_to_bf16(out_v);
            float vv = v[((size_t)b * n_kv + kvh) * head_dim + tid];
            v_ring[kv_off] = mg_f32_to_bf16(vv);
        }
    }
}

// Causal GQA over BF16 ring KV cache with fused sigmoid output gating (`* sigmoid(attn_gate)`).
// Uses 4 warps per query head (128 threads) with online softmax in registers + 4-warp shared merge.
// Grid: (n_heads, batch, 1), Block: (128, 1, 1). Requires `head_dim <= 128`.
extern "C" __global__ void mg_attn_ring_gated(const float* q, const unsigned short* k_ring,
                                              const unsigned short* v_ring, const float* attn_gate, float* out,
                                              unsigned int n_heads, unsigned int n_kv, unsigned int head_dim,
                                              unsigned int kv_cap, unsigned int start_pos, unsigned int window) {
    __shared__ float q_sh[128];
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][128];

    unsigned int h = blockIdx.x;
    unsigned int b = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int kvh = h / (n_heads / n_kv);
    unsigned int q_off = ((size_t)b * n_heads + h) * head_dim;

    if (tid < head_dim) {
        q_sh[tid] = q[q_off + tid];
    }
    __syncthreads();

    unsigned int seq_len = start_pos + b + 1u;
    unsigned int start = (window == 0u || seq_len <= window) ? 0u : (seq_len - window);
    float inv_sqrt_hd = rsqrtf((float)head_dim);

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    size_t kv_stride = (size_t)n_kv * head_dim;
    size_t head_off = (size_t)kvh * head_dim;

    for (unsigned int t = start + warp; t < seq_len; t += 4u) {
        unsigned int slot = t % kv_cap;
        const unsigned short* k_row = k_ring + (size_t)slot * kv_stride + head_off;
        const unsigned short* v_row = v_ring + (size_t)slot * kv_stride + head_off;

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int d = lane + (unsigned int)i * 32u;
            if (d < head_dim) {
                dot += q_sh[d] * mg_bf16_to_f32(k_row[d]);
            }
        }
        float score = mg_warp_sum(dot) * inv_sqrt_hd;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int d = lane + (unsigned int)i * 32u;
            if (d < head_dim) {
                acc[i] = acc[i] * alpha + p * mg_bf16_to_f32(v_row[d]);
            }
        }
        m_w = m_new;
    }

    if (lane == 0u) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int d = lane + (unsigned int)i * 32u;
        if (d < head_dim) {
            s_acc[warp][d] = acc[i];
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        float m_all = -3.402823466e+38f;
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float val = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                float scale = expf(s_m[w] - m_all);
                l_all += s_l[w] * scale;
                val += s_acc[w][tid] * scale;
            }
        }
        float g = attn_gate[q_off + tid];
        out[q_off + tid] = (val / l_all) / (1.0f + expf(-g));
    }
}

// Native sm_121a Tensor Core W4A16 NVFP4 prefill GEMM (`m16n8k16.row.col.f32.bf16.bf16.f32`).
// Each 256-thread block (8 warps) computes a 16-token x 128-row output tile (16 rows per warp),
// sharing a 16 x 64 BF16 activation tile in shared memory and decoding each 16-weight NVFP4 block
// directly into the `m16n8k16` B operand registers with zero shared memory for weights.
// Requires `cols % 16 == 0`. Grid: (ceil(rows / 128), ceil(batch / 16), 1), Block: (256, 1, 1).
extern "C" __global__ void mg_nvfp4_gemm_tc(const unsigned char* codes, const unsigned char* scales, float scale2,
                                            const float* x, float* y, unsigned int rows, unsigned int cols,
                                            unsigned int batch) {
    __shared__ unsigned short a_sh[16][68];
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = (lane & 3u) << 1;

    unsigned int m_base = blockIdx.y * 16u;
    unsigned int n_base = blockIdx.x * 128u + warp * 16u;

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;

    unsigned int row0 = n_base + g;
    unsigned int row1 = n_base + 8u + g;
    size_t code_stride = cols / 2u;
    size_t scale_stride = cols / 16u;
    const unsigned char* r0_codes = (row0 < rows) ? (codes + (size_t)row0 * code_stride) : nullptr;
    const unsigned char* r0_scales = (row0 < rows) ? (scales + (size_t)row0 * scale_stride) : nullptr;
    const unsigned char* r1_codes = (row1 < rows) ? (codes + (size_t)row1 * code_stride) : nullptr;
    const unsigned char* r1_scales = (row1 < rows) ? (scales + (size_t)row1 * scale_stride) : nullptr;

    unsigned int m_ld = tid >> 4;
    unsigned int k_ld = (tid & 15u) << 2;

    for (unsigned int k0 = 0u; k0 < cols; k0 += 64u) {
        if (m_base + m_ld < batch && k0 + k_ld < cols) {
            float4 fv = *reinterpret_cast<const float4*>(x + (size_t)(m_base + m_ld) * cols + k0 + k_ld);
            a_sh[m_ld][k_ld] = mg_f32_to_bf16(fv.x);
            a_sh[m_ld][k_ld + 1u] = mg_f32_to_bf16(fv.y);
            a_sh[m_ld][k_ld + 2u] = mg_f32_to_bf16(fv.z);
            a_sh[m_ld][k_ld + 3u] = mg_f32_to_bf16(fv.w);
        } else {
            a_sh[m_ld][k_ld] = 0;
            a_sh[m_ld][k_ld + 1u] = 0;
            a_sh[m_ld][k_ld + 2u] = 0;
            a_sh[m_ld][k_ld + 3u] = 0;
        }
        __syncthreads();

#pragma unroll
        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            unsigned int k = k0 + sub * 16u;
            if (k >= cols) break;
            unsigned int blk = k >> 4;
            unsigned int ks = sub * 16u;

            unsigned int a0 = (unsigned int)a_sh[g][ks + t] | ((unsigned int)a_sh[g][ks + t + 1u] << 16);
            unsigned int a1 = (unsigned int)a_sh[g + 8u][ks + t] | ((unsigned int)a_sh[g + 8u][ks + t + 1u] << 16);
            unsigned int a2 = (unsigned int)a_sh[g][ks + 8u + t] | ((unsigned int)a_sh[g][ks + 9u + t] << 16);
            unsigned int a3 =
                (unsigned int)a_sh[g + 8u][ks + 8u + t] | ((unsigned int)a_sh[g + 8u][ks + 9u + t] << 16);

            unsigned int b0 = 0u, b1 = 0u;
            if (r0_codes != nullptr) {
                float sc = mg_decode_e4m3(r0_scales[blk]);
                float2 p0 = mg_decode_e2m1x2(r0_codes[blk * 8u + (lane & 3u)]);
                float2 p1 = mg_decode_e2m1x2(r0_codes[blk * 8u + 4u + (lane & 3u)]);
                b0 = mg_pack_bf16x2(p0.x * sc, p0.y * sc);
                b1 = mg_pack_bf16x2(p1.x * sc, p1.y * sc);
            }
            mg_mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);

            unsigned int c0 = 0u, c1 = 0u;
            if (r1_codes != nullptr) {
                float sc = mg_decode_e4m3(r1_scales[blk]);
                float2 p0 = mg_decode_e2m1x2(r1_codes[blk * 8u + (lane & 3u)]);
                float2 p1 = mg_decode_e2m1x2(r1_codes[blk * 8u + 4u + (lane & 3u)]);
                c0 = mg_pack_bf16x2(p0.x * sc, p0.y * sc);
                c1 = mg_pack_bf16x2(p1.x * sc, p1.y * sc);
            }
            mg_mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, c0, c1);
        }
        __syncthreads();
    }

    unsigned int n0 = n_base + t;
    unsigned int n1 = n_base + 8u + t;
    if (m_base + g < batch) {
        float* yrow = y + (size_t)(m_base + g) * rows;
        if (n0 < rows) yrow[n0] = d00 * scale2;
        if (n0 + 1u < rows) yrow[n0 + 1u] = d01 * scale2;
        if (n1 < rows) yrow[n1] = d10 * scale2;
        if (n1 + 1u < rows) yrow[n1 + 1u] = d11 * scale2;
    }
    if (m_base + g + 8u < batch) {
        float* yrow = y + (size_t)(m_base + g + 8u) * rows;
        if (n0 < rows) yrow[n0] = d02 * scale2;
        if (n0 + 1u < rows) yrow[n0 + 1u] = d03 * scale2;
        if (n1 < rows) yrow[n1] = d12 * scale2;
        if (n1 + 1u < rows) yrow[n1 + 1u] = d13 * scale2;
    }
}

// Elementwise SwiGLU activation: `gate_inout[i] = silu(gate_inout[i]) * up[i]`.
// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_silu_mul_inplace(float* gate_inout, const float* up, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate_inout[i];
        gate_inout[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

// Fused NVFP4 `lm_head` matvec + `output_multiplier` + `final_logit_softcapping` tanh softcap.
// Grid: (ceil(vocab / 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_lm_head_nvfp4_softcap(const unsigned char* codes, const unsigned char* scales,
                                                    float scale2, const float* x, float* logits, unsigned int vocab,
                                                    unsigned int hidden, float out_mult, float softcap) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row = blockIdx.x * 8u + warp;
    if (row >= vocab) return;

    unsigned int blocks = hidden / 16u;
    const uint2* row_codes = reinterpret_cast<const uint2*>(codes + (size_t)row * (hidden / 2u));
    const unsigned char* row_scales = scales + (size_t)row * blocks;

    float acc = 0.0f;
    for (unsigned int k = lane; k < blocks; k += 32u) {
        uint2 c = row_codes[k];
        float sc = mg_decode_e4m3(row_scales[k]);
        float2 p0, p1, p2, p3, p4, p5, p6, p7;
        mg_decode_e2m1x8(c.x, p0, p1, p2, p3);
        mg_decode_e2m1x8(c.y, p4, p5, p6, p7);
        const float4* xb = reinterpret_cast<const float4*>(x + k * 16u);
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float partial = (p0.x * f0.x + p0.y * f0.y + p1.x * f0.z + p1.y * f0.w) +
                        (p2.x * f1.x + p2.y * f1.y + p3.x * f1.z + p3.y * f1.w) +
                        (p4.x * f2.x + p4.y * f2.y + p5.x * f2.z + p5.y * f2.w) +
                        (p6.x * f3.x + p6.y * f3.y + p7.x * f3.z + p7.y * f3.w);
        acc += partial * sc;
    }
    float sum = mg_warp_sum(acc) * scale2;
    if (lane == 0u) {
        logits[row] = softcap * tanhf((sum * out_mult) / softcap);
    }
}

// BF16 counterpart to `mg_lm_head_nvfp4_softcap`.
// Grid: (ceil(vocab / 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_lm_head_bf16_softcap(const unsigned short* w, const float* x, float* logits,
                                                   unsigned int vocab, unsigned int hidden, float out_mult,
                                                   float softcap) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row = blockIdx.x * 8u + warp;
    if (row >= vocab) return;

    const unsigned short* wrow = w + (size_t)row * hidden;
    float acc = 0.0f;
    for (unsigned int c = lane; c < hidden; c += 32u) {
        acc += mg_bf16_to_f32(wrow[c]) * x[c];
    }
    float sum = mg_warp_sum(acc);
    if (lane == 0u) {
        logits[row] = softcap * tanhf((sum * out_mult) / softcap);
    }
}

// High-bandwidth uint4 (32 weights/lane) NVFP4 `lm_head` + softcap. Requires `hidden % 32 == 0`.
// Grid: (ceil(vocab / 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_lm_head_nvfp4_softcap_vec4(const unsigned char* codes, const unsigned char* scales,
                                                         float scale2, const float* x, float* logits,
                                                         unsigned int vocab, unsigned int hidden, float out_mult,
                                                         float softcap) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row = blockIdx.x * 8u + warp;
    if (row >= vocab) return;

    unsigned int pairs = hidden / 32u;
    const uint4* row_codes = reinterpret_cast<const uint4*>(codes + (size_t)row * (hidden / 2u));
    const unsigned short* row_scales = reinterpret_cast<const unsigned short*>(scales + (size_t)row * (hidden / 16u));

    float acc = 0.0f;
    for (unsigned int p = lane; p < pairs; p += 32u) {
        uint4 c = row_codes[p];
        unsigned short sc2 = row_scales[p];
        float2 sc = mg_decode_e4m3x2((unsigned char)(sc2 & 0xffu), (unsigned char)(sc2 >> 8));
        const float4* xb = reinterpret_cast<const float4*>(x + p * 32u);

        float2 a0, a1, a2, a3, a4, a5, a6, a7;
        mg_decode_e2m1x8(c.x, a0, a1, a2, a3);
        mg_decode_e2m1x8(c.y, a4, a5, a6, a7);
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float p0 = (a0.x * f0.x + a0.y * f0.y + a1.x * f0.z + a1.y * f0.w) +
                   (a2.x * f1.x + a2.y * f1.y + a3.x * f1.z + a3.y * f1.w) +
                   (a4.x * f2.x + a4.y * f2.y + a5.x * f2.z + a5.y * f2.w) +
                   (a6.x * f3.x + a6.y * f3.y + a7.x * f3.z + a7.y * f3.w);

        mg_decode_e2m1x8(c.z, a0, a1, a2, a3);
        mg_decode_e2m1x8(c.w, a4, a5, a6, a7);
        float4 f4 = xb[4], f5 = xb[5], f6 = xb[6], f7 = xb[7];
        float p1 = (a0.x * f4.x + a0.y * f4.y + a1.x * f4.z + a1.y * f4.w) +
                   (a2.x * f5.x + a2.y * f5.y + a3.x * f5.z + a3.y * f5.w) +
                   (a4.x * f6.x + a4.y * f6.y + a5.x * f6.z + a5.y * f6.w) +
                   (a6.x * f7.x + a6.y * f7.y + a7.x * f7.z + a7.y * f7.w);
        acc += p0 * sc.x + p1 * sc.y;
    }
    float sum = mg_warp_sum(acc) * scale2;
    if (lane == 0u) {
        logits[row] = softcap * tanhf((sum * out_mult) / softcap);
    }
}

// 2-stage deterministic GPU argmax (ties break to lowest index).
// Stage 1: Grid (n_blocks, 1, 1), Block (256, 1, 1), each block reduces a chunk into block_vals/block_ids.
extern "C" __global__ void mg_argmax_stage1(const float* x, float* block_vals, unsigned int* block_ids,
                                            unsigned int n) {
    __shared__ float s_val[8];
    __shared__ unsigned int s_id[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int stride = gridDim.x * 256u;

    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0xffffffffu;
    for (unsigned int i = blockIdx.x * 256u + tid; i < n; i += stride) {
        float v = x[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[warp] = best_v;
        s_id[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = s_val[0];
        unsigned int bi = s_id[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi)) {
                bv = s_val[w];
                bi = s_id[w];
            }
        }
        block_vals[blockIdx.x] = bv;
        block_ids[blockIdx.x] = bi;
    }
}

// Stage 2: Grid (1, 1, 1), Block (256, 1, 1). Reduces `n_blocks <= 256` into `out_id[0]`.
extern "C" __global__ void mg_argmax_stage2(const float* block_vals, const unsigned int* block_ids,
                                            unsigned int* out_id, unsigned int n_blocks) {
    __shared__ float s_val[8];
    __shared__ unsigned int s_id[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    float best_v = (tid < n_blocks) ? block_vals[tid] : -3.402823466e+38f;
    unsigned int best_i = (tid < n_blocks) ? block_ids[tid] : 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
        unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[warp] = best_v;
        s_id[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = s_val[0];
        unsigned int bi = s_id[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi)) {
                bv = s_val[w];
                bi = s_id[w];
            }
        }
        out_id[0] = bi;
    }
}

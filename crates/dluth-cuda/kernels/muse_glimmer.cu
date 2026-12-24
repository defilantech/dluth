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

// Warp-per-row BF16 GEMV / small-batch GEMM with 16-byte `uint4` (8 BF16s/lane) coalesced loads
// when `cols % 8 == 0`. Grid: (ceil(rows / 8), ceil(batch / 8), 1), Block: (256, 1, 1).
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

    if ((cols & 7u) == 0u) {
        unsigned int chunks = cols >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
        for (unsigned int k = lane; k < chunks; k += 32u) {
            uint4 wv = w4[k];
            float w0 = mg_bf16_to_f32((unsigned short)(wv.x & 0xffffu));
            float w1 = mg_bf16_to_f32((unsigned short)(wv.x >> 16));
            float w2 = mg_bf16_to_f32((unsigned short)(wv.y & 0xffffu));
            float w3 = mg_bf16_to_f32((unsigned short)(wv.y >> 16));
            float w4f = mg_bf16_to_f32((unsigned short)(wv.z & 0xffffu));
            float w5 = mg_bf16_to_f32((unsigned short)(wv.z >> 16));
            float w6 = mg_bf16_to_f32((unsigned short)(wv.w & 0xffffu));
            float w7 = mg_bf16_to_f32((unsigned short)(wv.w >> 16));
            for (unsigned int b = 0; b < bn; ++b) {
                const float4* xb = reinterpret_cast<const float4*>(x + (size_t)(b0 + b) * cols + k * 8u);
                float4 f0 = xb[0], f1 = xb[1];
                acc[b] += (w0 * f0.x + w1 * f0.y + w2 * f0.z + w3 * f0.w) +
                          (w4f * f1.x + w5 * f1.y + w6 * f1.z + w7 * f1.w);
            }
        }
    } else {
        for (unsigned int c = lane; c < cols; c += 32u) {
            float wv = mg_bf16_to_f32(wrow[c]);
            for (unsigned int b = 0; b < bn; ++b) {
                acc[b] += wv * x[(size_t)(b0 + b) * cols + c];
            }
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

// Native sm_121a Tensor Core W4A16 NVFP4 GEMM (`m16n8k16.row.col.f32.bf16.bf16.f32`).
// Each 256-thread block (8 warps) computes up to a 64-token x 64-row output tile (8 rows/warp,
// 1..4 M-subtiles of 16 tokens), loading 64 rows x 64 weights via coalesced 16-byte `uint4` loads
// into shared memory and reusing each decoded NVFP4 B fragment across all active M-subtiles.
// Requires `cols % 16 == 0`. Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (256, 1, 1).
extern "C" __global__ void mg_nvfp4_gemm_tc(const unsigned char* codes, const unsigned char* scales, float scale2,
                                            const float* x, float* y, unsigned int rows, unsigned int cols,
                                            unsigned int batch) {
    __shared__ unsigned short a_sh[64][68];
    __shared__ unsigned char w_codes_sh[64][32];
    __shared__ unsigned char w_scales_sh[64][4];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = (lane & 3u) << 1;

    unsigned int m_base = blockIdx.y * 64u;
    unsigned int n_base = blockIdx.x * 64u;
    unsigned int m_rem = (batch > m_base) ? (batch - m_base) : 0u;
    unsigned int m_tiles = (m_rem >= 64u) ? 4u : ((m_rem + 15u) >> 4);
    if (m_tiles == 0u) return;

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
    float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;

    size_t code_stride = cols / 2u;
    size_t scale_stride = cols / 16u;
    bool aligned32 = (cols & 31u) == 0u;

    unsigned int m_ld = tid >> 4;
    unsigned int k_ld = (tid & 15u) << 2;
    unsigned int wr_load = tid >> 1;
    unsigned int wh_load = tid & 1u;
    unsigned int sr_load = tid >> 2;
    unsigned int sb_load = tid & 3u;
    unsigned int wr_mma = warp * 8u + g;

    for (unsigned int k0 = 0u; k0 < cols; k0 += 64u) {
        // 1. Coalesced 16-byte `uint4` weight load (64 rows x 32 bytes = 128 uint4s).
        if (tid < 128u) {
            unsigned int gr = n_base + wr_load;
            unsigned int k_start = k0 + wh_load * 32u;
            uint4* dst = reinterpret_cast<uint4*>(&w_codes_sh[wr_load][wh_load * 16u]);
            if (gr < rows && aligned32 && k_start + 32u <= cols) {
                *dst = *reinterpret_cast<const uint4*>(codes + (size_t)gr * code_stride + (k_start >> 1));
            } else if (gr < rows && k_start < cols) {
                unsigned char* dst_b = &w_codes_sh[wr_load][wh_load * 16u];
                const unsigned char* src_b = codes + (size_t)gr * code_stride + (k_start >> 1);
                unsigned int avail = (cols - k_start) >> 1;
                if (avail > 16u) avail = 16u;
                for (unsigned int bi = 0u; bi < 16u; ++bi) {
                    dst_b[bi] = (bi < avail) ? src_b[bi] : 0u;
                }
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // 2. Coalesced E4M3 block scale load (64 rows x 4 blocks = 256 bytes).
        {
            unsigned int gr = n_base + sr_load;
            unsigned int blk = (k0 >> 4) + sb_load;
            w_scales_sh[sr_load][sb_load] =
                (gr < rows && blk < scale_stride) ? scales[(size_t)gr * scale_stride + blk] : 0u;
        }
        // 3. Coalesced float4 activation load for active M-subtiles only.
        for (unsigned int ms = 0u; ms < m_tiles; ++ms) {
            unsigned int ml = ms * 16u + m_ld;
            if (m_base + ml < batch && k0 + k_ld < cols) {
                float4 fv = *reinterpret_cast<const float4*>(x + (size_t)(m_base + ml) * cols + k0 + k_ld);
                a_sh[ml][k_ld] = mg_f32_to_bf16(fv.x);
                a_sh[ml][k_ld + 1u] = mg_f32_to_bf16(fv.y);
                a_sh[ml][k_ld + 2u] = mg_f32_to_bf16(fv.z);
                a_sh[ml][k_ld + 3u] = mg_f32_to_bf16(fv.w);
            } else {
                a_sh[ml][k_ld] = 0;
                a_sh[ml][k_ld + 1u] = 0;
                a_sh[ml][k_ld + 2u] = 0;
                a_sh[ml][k_ld + 3u] = 0;
            }
        }
        __syncthreads();

#pragma unroll
        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            if (k0 + sub * 16u >= cols) break;
            unsigned int ks = sub * 16u;

            float sc = mg_decode_e4m3(w_scales_sh[wr_mma][sub]);
            float2 p0 = mg_decode_e2m1x2(w_codes_sh[wr_mma][sub * 8u + (lane & 3u)]);
            float2 p1 = mg_decode_e2m1x2(w_codes_sh[wr_mma][sub * 8u + 4u + (lane & 3u)]);
            unsigned int b0 = mg_pack_bf16x2(p0.x * sc, p0.y * sc);
            unsigned int b1 = mg_pack_bf16x2(p1.x * sc, p1.y * sc);

            {
                unsigned int a0 = (unsigned int)a_sh[g][ks + t] | ((unsigned int)a_sh[g][ks + t + 1u] << 16);
                unsigned int a1 = (unsigned int)a_sh[g + 8u][ks + t] | ((unsigned int)a_sh[g + 8u][ks + t + 1u] << 16);
                unsigned int a2 = (unsigned int)a_sh[g][ks + 8u + t] | ((unsigned int)a_sh[g][ks + 9u + t] << 16);
                unsigned int a3 =
                    (unsigned int)a_sh[g + 8u][ks + 8u + t] | ((unsigned int)a_sh[g + 8u][ks + 9u + t] << 16);
                mg_mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
            }
            if (m_tiles > 1u) {
                unsigned int a0 =
                    (unsigned int)a_sh[16u + g][ks + t] | ((unsigned int)a_sh[16u + g][ks + t + 1u] << 16);
                unsigned int a1 =
                    (unsigned int)a_sh[24u + g][ks + t] | ((unsigned int)a_sh[24u + g][ks + t + 1u] << 16);
                unsigned int a2 =
                    (unsigned int)a_sh[16u + g][ks + 8u + t] | ((unsigned int)a_sh[16u + g][ks + 9u + t] << 16);
                unsigned int a3 =
                    (unsigned int)a_sh[24u + g][ks + 8u + t] | ((unsigned int)a_sh[24u + g][ks + 9u + t] << 16);
                mg_mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, b0, b1);
            }
            if (m_tiles > 2u) {
                unsigned int a0 =
                    (unsigned int)a_sh[32u + g][ks + t] | ((unsigned int)a_sh[32u + g][ks + t + 1u] << 16);
                unsigned int a1 =
                    (unsigned int)a_sh[40u + g][ks + t] | ((unsigned int)a_sh[40u + g][ks + t + 1u] << 16);
                unsigned int a2 =
                    (unsigned int)a_sh[32u + g][ks + 8u + t] | ((unsigned int)a_sh[32u + g][ks + 9u + t] << 16);
                unsigned int a3 =
                    (unsigned int)a_sh[40u + g][ks + 8u + t] | ((unsigned int)a_sh[40u + g][ks + 9u + t] << 16);
                mg_mma_m16n8k16_bf16(d20, d21, d22, d23, a0, a1, a2, a3, b0, b1);
            }
            if (m_tiles > 3u) {
                unsigned int a0 =
                    (unsigned int)a_sh[48u + g][ks + t] | ((unsigned int)a_sh[48u + g][ks + t + 1u] << 16);
                unsigned int a1 =
                    (unsigned int)a_sh[56u + g][ks + t] | ((unsigned int)a_sh[56u + g][ks + t + 1u] << 16);
                unsigned int a2 =
                    (unsigned int)a_sh[48u + g][ks + 8u + t] | ((unsigned int)a_sh[48u + g][ks + 9u + t] << 16);
                unsigned int a3 =
                    (unsigned int)a_sh[56u + g][ks + 8u + t] | ((unsigned int)a_sh[56u + g][ks + 9u + t] << 16);
                mg_mma_m16n8k16_bf16(d30, d31, d32, d33, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    unsigned int n0 = n_base + warp * 8u + t;
    auto store_pair = [&](unsigned int r, float v0, float v1) {
        if (r < batch) {
            float* yrow = y + (size_t)r * rows;
            if (n0 < rows) yrow[n0] = v0 * scale2;
            if (n0 + 1u < rows) yrow[n0 + 1u] = v1 * scale2;
        }
    };
    store_pair(m_base + g, d00, d01);
    store_pair(m_base + g + 8u, d02, d03);
    if (m_tiles > 1u) {
        store_pair(m_base + 16u + g, d10, d11);
        store_pair(m_base + 24u + g, d12, d13);
    }
    if (m_tiles > 2u) {
        store_pair(m_base + 32u + g, d20, d21);
        store_pair(m_base + 40u + g, d22, d23);
    }
    if (m_tiles > 3u) {
        store_pair(m_base + 48u + g, d30, d31);
        store_pair(m_base + 56u + g, d32, d33);
    }
}

// --- Blackwell sm_121a native block-scaled NVFP4 MMA (`m16n8k64`) for dense B >= 2 GEMM & SwiGLU ---

#define MG_NVFP4_ACT_PIECES 3
#define MG_NVFP4_SROW 12

__device__ __forceinline__ void mg_cp_async_16(void* dst_smem, const void* src_gmem, bool pred) {
    unsigned int dst = static_cast<unsigned int>(__cvta_generic_to_shared(dst_smem));
    unsigned int src_size = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src_gmem), "r"(src_size)
                 : "memory");
}

__device__ __forceinline__ void mg_cp_async_4(void* dst_smem, const void* src_gmem, bool pred) {
    unsigned int dst = static_cast<unsigned int>(__cvta_generic_to_shared(dst_smem));
    unsigned int src_size = pred ? 4u : 0u;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src_gmem), "r"(src_size)
                 : "memory");
}

__device__ __forceinline__ void mg_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void mg_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void mg_mma_nvfp4_m16n8k64(float& d0, float& d1, float& d2, float& d3, unsigned int a0,
                                                      unsigned int a1, unsigned int a2, unsigned int a3,
                                                      unsigned int b0, unsigned int b1, unsigned int sa,
                                                      unsigned int sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

struct MgNvfp4GemmStage {
    unsigned int a_codes[64][MG_NVFP4_SROW];
    unsigned int a_scales[64];
    unsigned int b_codes[MG_NVFP4_ACT_PIECES][64][MG_NVFP4_SROW];
    unsigned int b_scales[MG_NVFP4_ACT_PIECES][64];
};
union MgNvfp4GemmSmem {
    MgNvfp4GemmStage st[2];
    float epi[64][68];
};

// 2-stage cp.async native sm_121a NVFP4 block-scaled MMA dense GEMM (`y = x @ W^T * scale2`)
// using 3-piece residual NVFP4 activations produced by `moe_nvfp4_quantize_acts`.
// Requires `rows % 64 == 0` and `cols % 64 == 0`.
// Grid: (rows / 64, ceil(batch / 64), 1), Block: (128, 1, 1).
extern "C" __global__ void mg_nvfp4_mma_gemm(const unsigned char* w_codes, const unsigned char* w_scales, float scale2,
                                             const unsigned char* act_codes, const unsigned char* act_scales,
                                             const float* act_gscales, float* y, unsigned int rows, unsigned int cols,
                                             unsigned int batch) {
    unsigned int m_tile = blockIdx.x;
    unsigned int n_base = blockIdx.y * 64u;
    if (n_base >= batch) return;
    unsigned int count = batch - n_base;
    if (count > 64u) count = 64u;
    unsigned int n_tiles = (count + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    __shared__ alignas(16) MgNvfp4GemmSmem smem;
    __shared__ float s_g0[64];
    __shared__ float s_g1[64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 64u) {
        bool live = tid < count;
        unsigned int tok = n_base + tid;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tok] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tok + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t piece_code_stride = (size_t)batch * code_row_stride;
    size_t piece_scale_stride = (size_t)batch * scale_row_stride;

    const unsigned char* wc_base = w_codes + (size_t)(m_tile * 64u) * code_row_stride;
    const unsigned char* ws_base = w_scales + (size_t)(m_tile * 64u) * scale_row_stride;

    unsigned int ar = tid >> 1;
    unsigned int ah = tid & 1u;
    const unsigned char* a_row_ptr = wc_base + (size_t)ar * code_row_stride + ah * 16u;

    unsigned int bn_ld = tid >> 1;
    unsigned int bh = tid & 1u;
    bool b_in_active = bn_ld < active_n;
    bool b_live = bn_ld < count;
    const unsigned char* b0_row_ptr = act_codes + (size_t)(n_base + (b_live ? bn_ld : 0u)) * code_row_stride + bh * 16u;

    unsigned int sc_half = tid >> 6;
    unsigned int sc_idx = tid & 63u;
    bool sc_b_active = sc_idx < active_n;
    bool sc_b_live = sc_idx < count;
    unsigned int sc_tok = n_base + (sc_b_live ? sc_idx : 0u);
    const unsigned char* as_ptr = (sc_half == 0u) ? (ws_base + (size_t)sc_idx * scale_row_stride) : nullptr;
    const unsigned char* bs_ptr = act_scales + (size_t)sc_half * piece_scale_stride + (size_t)sc_tok * scale_row_stride;
    const unsigned char* bs2_ptr =
        (sc_half == 0u) ? (act_scales + 2u * piece_scale_stride + (size_t)sc_tok * scale_row_stride) : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 32u;
        size_t soff = (size_t)kt * 4u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[ar][ah * 4u], a_row_ptr + coff, true);
        if (b_in_active) {
            mg_cp_async_16(&smem.st[st_idx].b_codes[0][bn_ld][bh * 4u], b0_row_ptr + coff, b_live);
            mg_cp_async_16(&smem.st[st_idx].b_codes[1][bn_ld][bh * 4u], b0_row_ptr + piece_code_stride + coff, b_live);
            mg_cp_async_16(&smem.st[st_idx].b_codes[2][bn_ld][bh * 4u], b0_row_ptr + 2u * piece_code_stride + coff,
                           b_live);
        }
        if (sc_half == 0u) {
            mg_cp_async_4(&smem.st[st_idx].a_scales[sc_idx], as_ptr + soff, true);
            if (sc_b_active) {
                mg_cp_async_4(&smem.st[st_idx].b_scales[2][sc_idx], bs2_ptr + soff, sc_b_live);
            }
        }
        if (sc_b_active) {
            mg_cp_async_4(&smem.st[st_idx].b_scales[sc_half][sc_idx], bs_ptr + soff, sc_b_live);
        }
        mg_cp_async_commit();
    };

    float d_hi[8][4];
    float d_lo[8][4];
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
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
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
                mg_mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1, sa,
                                      sb);

                unsigned int b0_1 = smem.st[cur].b_codes[1][bn][t];
                unsigned int b1_1 = smem.st[cur].b_codes[1][bn][4u + t];
                unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn] : 0u;
                mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_1, b1_1,
                                      sa, sb_1);

                unsigned int b0_2 = smem.st[cur].b_codes[2][bn][t];
                unsigned int b1_2 = smem.st[cur].b_codes[2][bn][4u + t];
                unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn] : 0u;
                mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_2, b1_2,
                                      sa, sb_2);
            }
        }
        __syncthreads();
    }

    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
#pragma unroll
    for (unsigned int nt = 0u; nt < 8u; ++nt) {
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < count) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                smem.epi[col0][r0_smem] = (d_hi[nt][0] * g0 + d_lo[nt][0] * g1) * scale2;
                smem.epi[col0][r1_smem] = (d_hi[nt][2] * g0 + d_lo[nt][2] * g1) * scale2;
            }
            if (col1 < count) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.epi[col1][r0_smem] = (d_hi[nt][1] * g0 + d_lo[nt][1] * g1) * scale2;
                smem.epi[col1][r1_smem] = (d_hi[nt][3] * g0 + d_lo[nt][3] * g1) * scale2;
            }
        }
    }
    __syncthreads();

    // Coalesced float4 output store: 128 threads = 8 rows x 16 float4s (64 floats per row).
    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    for (unsigned int ln = tid >> 4; ln < count; ln += 8u) {
        float4 out_v = *reinterpret_cast<const float4*>(&smem.epi[ln][r_vec]);
        *reinterpret_cast<float4*>(y + (size_t)(n_base + ln) * rows + row_base) = out_v;
    }
}

struct MgNvfp4GateUpStage {
    unsigned int a_codes[2][64][MG_NVFP4_SROW];
    unsigned int a_scales[2][64];
    unsigned int b_codes[MG_NVFP4_ACT_PIECES][64][MG_NVFP4_SROW];
    unsigned int b_scales[MG_NVFP4_ACT_PIECES][64];
};
struct MgNvfp4GateUpEpi {
    float gate[32][68];
    float up[32][68];
};
union MgNvfp4GateUpSmem {
    MgNvfp4GateUpStage st[2];
    MgNvfp4GateUpEpi epi;
};

template <unsigned int HALF>
__device__ __forceinline__ void mg_gate_up_epi_half(MgNvfp4GateUpEpi& epi, const float d_hi[8][4],
                                                    const float d_lo[8][4], const float s_g0[64], const float s_g1[64],
                                                    float* gated, unsigned int inter, unsigned int m_tile,
                                                    unsigned int n_base, unsigned int count, unsigned int n_tiles,
                                                    unsigned int is_up, unsigned int r0_smem, unsigned int r1_smem,
                                                    unsigned int t, unsigned int tid, float s2) {
    constexpr unsigned int n_start = HALF * 32u;
    constexpr unsigned int nt_lo = HALF * 4u;
    unsigned int n_end = count < (n_start + 32u) ? count : (n_start + 32u);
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
        float4 gv = *reinterpret_cast<const float4*>(&epi.gate[ln][r_vec]);
        float4 uv = *reinterpret_cast<const float4*>(&epi.up[ln][r_vec]);
        float4 out_v;
        out_v.x = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
        out_v.y = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
        out_v.z = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
        out_v.w = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
        *reinterpret_cast<float4*>(gated + (size_t)(n_base + n_start + ln) * inter + row_base) = out_v;
    }
}

// Fused 2-stage cp.async native sm_121a NVFP4 MMA gate + up + SwiGLU.
// Requires `inter % 64 == 0` and `cols % 64 == 0`.
// Grid: (inter / 64, ceil(batch / 64), 1), Block: (256, 1, 1).
extern "C" __global__ void mg_nvfp4_mma_gate_up_swiglu(const unsigned char* gate_codes,
                                                       const unsigned char* gate_scales, float gate_scale2,
                                                       const unsigned char* up_codes, const unsigned char* up_scales,
                                                       float up_scale2, const unsigned char* act_codes,
                                                       const unsigned char* act_scales, const float* act_gscales,
                                                       float* gated, unsigned int inter, unsigned int cols,
                                                       unsigned int batch) {
    unsigned int m_tile = blockIdx.x;
    unsigned int n_base = blockIdx.y * 64u;
    if (n_base >= batch) return;
    unsigned int count = batch - n_base;
    if (count > 64u) count = 64u;
    unsigned int n_tiles = (count + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    __shared__ alignas(16) MgNvfp4GateUpSmem smem;
    __shared__ float s_g0[64];
    __shared__ float s_g1[64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int m_warp = warp >> 1;
    unsigned int is_up = warp & 1u;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 64u) {
        bool live = tid < count;
        unsigned int tok = n_base + tid;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tok] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tok + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t piece_code_stride = (size_t)batch * code_row_stride;
    size_t piece_scale_stride = (size_t)batch * scale_row_stride;

    const unsigned char* gc_base = gate_codes + (size_t)(m_tile * 64u) * code_row_stride;
    const unsigned char* gs_base = gate_scales + (size_t)(m_tile * 64u) * scale_row_stride;
    const unsigned char* uc_base = up_codes + (size_t)(m_tile * 64u) * code_row_stride;
    const unsigned char* us_base = up_scales + (size_t)(m_tile * 64u) * scale_row_stride;

    unsigned int am = tid >> 7;
    unsigned int ar = (tid >> 1) & 63u;
    unsigned int ah = tid & 1u;
    const unsigned char* a_row_ptr = ((am == 0u) ? gc_base : uc_base) + (size_t)ar * code_row_stride + ah * 16u;

    unsigned int bp = tid >> 7;
    unsigned int bn_ld = (tid >> 1) & 63u;
    unsigned int bh = tid & 1u;
    bool b_in_active = bn_ld < active_n;
    bool b_live = bn_ld < count;
    const unsigned char* b_row_ptr = act_codes + (size_t)bp * piece_code_stride +
                                     (size_t)(n_base + (b_live ? bn_ld : 0u)) * code_row_stride + bh * 16u;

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
        unsigned int tok = n_base + (sc_live ? sc_idx : 0u);
        sc_ptr = act_scales + (size_t)sp * piece_scale_stride + (size_t)tok * scale_row_stride;
    }
    bool bs2_need = tid < active_n;
    bool bs2_live = tid < count;
    const unsigned char* bs2_ptr =
        (tid < 64u) ? (act_scales + 2u * piece_scale_stride + (size_t)(n_base + (bs2_live ? tid : 0u)) * scale_row_stride)
                    : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 32u;
        size_t soff = (size_t)kt * 4u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[am][ar][ah * 4u], a_row_ptr + coff, true);
        if (b_in_active) {
            mg_cp_async_16(&smem.st[st_idx].b_codes[bp][bn_ld][bh * 4u], b_row_ptr + coff, b_live);
            if (bp == 0u) {
                mg_cp_async_16(&smem.st[st_idx].b_codes[2][bn_ld][bh * 4u],
                               b_row_ptr + 2u * piece_code_stride + coff, b_live);
            }
        }
        if (sc_need) {
            unsigned int* sc_dst = (sc_grp < 2u) ? &smem.st[st_idx].a_scales[sc_grp][sc_idx]
                                                 : &smem.st[st_idx].b_scales[sc_grp - 2u][sc_idx];
            mg_cp_async_4(sc_dst, sc_ptr + soff, sc_live);
        }
        if (tid < 64u && bs2_need) {
            mg_cp_async_4(&smem.st[st_idx].b_scales[2][tid], bs2_ptr + soff, bs2_live);
        }
        mg_cp_async_commit();
    };

    float d_hi[8][4];
    float d_lo[8][4];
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
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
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
                mg_mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1, sa,
                                      sb);

                unsigned int b0_1 = smem.st[cur].b_codes[1][bn][t];
                unsigned int b1_1 = smem.st[cur].b_codes[1][bn][4u + t];
                unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn] : 0u;
                mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_1, b1_1,
                                      sa, sb_1);

                unsigned int b0_2 = smem.st[cur].b_codes[2][bn][t];
                unsigned int b1_2 = smem.st[cur].b_codes[2][bn][4u + t];
                unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn] : 0u;
                mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_2, b1_2,
                                      sa, sb_2);
            }
        }
        __syncthreads();
    }

    float s2 = is_up ? up_scale2 : gate_scale2;
    mg_gate_up_epi_half<0u>(smem.epi, d_hi, d_lo, s_g0, s_g1, gated, inter, m_tile, n_base, count, n_tiles, is_up,
                            r0_smem, r1_smem, t, tid, s2);
    if (count > 32u) {
        __syncthreads();
        mg_gate_up_epi_half<1u>(smem.epi, d_hi, d_lo, s_g0, s_g1, gated, inter, m_tile, n_base, count, n_tiles, is_up,
                                r0_smem, r1_smem, t, tid, s2);
    }
}

// Compact low-register/low-smem `batch <= 16` specialization of `mg_nvfp4_mma_gemm`.
// Uses `d_hi[2][4]` + `d_lo[2][4]` (16 accumulator regs vs 64) and 11.6 KB smem (vs 26.6 KB)
// so 4+ CTAs/SM stay resident on GB10 to saturate HBM bandwidth during DFlash-2 draft & verify.
// Requires `rows % 64 == 0`, `cols % 64 == 0`, and `1 <= batch <= 16`.
// Grid: (rows / 64, 1, 1), Block: (128, 1, 1).
struct MgNvfp4GemmB16Stage {
    unsigned int a_codes[64][MG_NVFP4_SROW];
    unsigned int a_scales[64];
    unsigned int b_codes[MG_NVFP4_ACT_PIECES][16][MG_NVFP4_SROW];
    unsigned int b_scales[MG_NVFP4_ACT_PIECES][16];
};
union MgNvfp4GemmB16Smem {
    MgNvfp4GemmB16Stage st[2];
    float epi[16][68];
};

extern "C" __global__ void mg_nvfp4_mma_gemm_b16(const unsigned char* w_codes, const unsigned char* w_scales,
                                                 float scale2, const unsigned char* act_codes,
                                                 const unsigned char* act_scales, const float* act_gscales, float* y,
                                                 unsigned int rows, unsigned int cols, unsigned int batch) {
    unsigned int m_tile = blockIdx.x;
    unsigned int n_tiles = (batch + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    __shared__ alignas(16) MgNvfp4GemmB16Smem smem;
    __shared__ float s_g0[16];
    __shared__ float s_g1[16];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 16u) {
        bool live = tid < batch;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tid] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tid + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t piece_code_stride = (size_t)batch * code_row_stride;
    size_t piece_scale_stride = (size_t)batch * scale_row_stride;

    const unsigned char* wc_base = w_codes + (size_t)(m_tile * 64u) * code_row_stride;
    const unsigned char* ws_base = w_scales + (size_t)(m_tile * 64u) * scale_row_stride;

    unsigned int ar = tid >> 1;
    unsigned int ah = tid & 1u;
    const unsigned char* a_row_ptr = wc_base + (size_t)ar * code_row_stride + ah * 16u;

    // 96 threads (tid < 96) load 3 pieces x 16 rows x 2 halves = 96 cp.async_16 transfers.
    unsigned int bp = tid >> 5;       // 0, 1, 2
    unsigned int bn_ld = (tid & 31u) >> 1; // 0..15
    unsigned int bh = tid & 1u;
    bool b_load = (tid < 96u) && (bn_ld < active_n);
    bool b_live = bn_ld < batch;
    const unsigned char* b_row_ptr =
        b_load ? (act_codes + (size_t)bp * piece_code_stride + (size_t)(b_live ? bn_ld : 0u) * code_row_stride +
                  bh * 16u)
               : nullptr;

    unsigned int sc_p = (tid >= 64u) ? ((tid - 64u) >> 4) : 0u; // 0, 1, 2 for tid in 64..111
    unsigned int sc_n = (tid - 64u) & 15u;
    bool sc_b_load = (tid >= 64u && tid < 112u) && (sc_n < active_n);
    bool sc_b_live = sc_n < batch;
    const unsigned char* bs_ptr =
        sc_b_load ? (act_scales + (size_t)sc_p * piece_scale_stride + (size_t)(sc_b_live ? sc_n : 0u) * scale_row_stride)
                  : nullptr;
    const unsigned char* as_ptr = (tid < 64u) ? (ws_base + (size_t)tid * scale_row_stride) : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 32u;
        size_t soff = (size_t)kt * 4u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[ar][ah * 4u], a_row_ptr + coff, true);
        if (b_load) {
            mg_cp_async_16(&smem.st[st_idx].b_codes[bp][bn_ld][bh * 4u], b_row_ptr + coff, b_live);
        }
        if (tid < 64u) {
            mg_cp_async_4(&smem.st[st_idx].a_scales[tid], as_ptr + soff, true);
        } else if (sc_b_load) {
            mg_cp_async_4(&smem.st[st_idx].b_scales[sc_p][sc_n], bs_ptr + soff, sc_b_live);
        }
        mg_cp_async_commit();
    };

    float d_hi[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d_lo[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    unsigned int k_tiles = cols >> 6;
    load_stage(0u, 0u);

    unsigned int r0_smem = warp * 16u + g;
    unsigned int r1_smem = r0_smem + 8u;

    for (unsigned int kt = 0u; kt < k_tiles; ++kt) {
        unsigned int cur = kt & 1u;
        if (kt + 1u < k_tiles) {
            load_stage(cur ^ 1u, kt + 1u);
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

        unsigned int a0 = smem.st[cur].a_codes[r0_smem][t];
        unsigned int a1 = smem.st[cur].a_codes[r1_smem][t];
        unsigned int a2 = smem.st[cur].a_codes[r0_smem][4u + t];
        unsigned int a3 = smem.st[cur].a_codes[r1_smem][4u + t];
        unsigned int sa = (t == 0u) ? smem.st[cur].a_scales[r0_smem]
                        : ((t == 1u) ? smem.st[cur].a_scales[r1_smem] : 0u);

#pragma unroll
        for (unsigned int nt = 0u; nt < 2u; ++nt) {
            if (nt < n_tiles) {
                unsigned int bn = nt * 8u + g;
                unsigned int b0 = smem.st[cur].b_codes[0][bn][t];
                unsigned int b1 = smem.st[cur].b_codes[0][bn][4u + t];
                unsigned int sb = (t == 0u) ? smem.st[cur].b_scales[0][bn] : 0u;
                mg_mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1, sa,
                                      sb);

                unsigned int b0_1 = smem.st[cur].b_codes[1][bn][t];
                unsigned int b1_1 = smem.st[cur].b_codes[1][bn][4u + t];
                unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn] : 0u;
                mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_1, b1_1,
                                      sa, sb_1);

                unsigned int b0_2 = smem.st[cur].b_codes[2][bn][t];
                unsigned int b1_2 = smem.st[cur].b_codes[2][bn][4u + t];
                unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn] : 0u;
                mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_2, b1_2,
                                      sa, sb_2);
            }
        }
        __syncthreads();
    }

    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
#pragma unroll
    for (unsigned int nt = 0u; nt < 2u; ++nt) {
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < batch) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                smem.epi[col0][r0_smem] = (d_hi[nt][0] * g0 + d_lo[nt][0] * g1) * scale2;
                smem.epi[col0][r1_smem] = (d_hi[nt][2] * g0 + d_lo[nt][2] * g1) * scale2;
            }
            if (col1 < batch) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.epi[col1][r0_smem] = (d_hi[nt][1] * g0 + d_lo[nt][1] * g1) * scale2;
                smem.epi[col1][r1_smem] = (d_hi[nt][3] * g0 + d_lo[nt][3] * g1) * scale2;
            }
        }
    }
    __syncthreads();

    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    for (unsigned int ln = tid >> 4; ln < batch; ln += 8u) {
        float4 out_v = *reinterpret_cast<const float4*>(&smem.epi[ln][r_vec]);
        *reinterpret_cast<float4*>(y + (size_t)ln * rows + row_base) = out_v;
    }
}

// Compact `batch <= 16` specialization of fused `mg_nvfp4_mma_gate_up_swiglu` (18.3 KB smem,
// 16 accumulator regs vs 64). Requires `inter % 64 == 0`, `cols % 64 == 0`, `1 <= batch <= 16`.
// Grid: (inter / 64, 1, 1), Block: (256, 1, 1).
struct MgNvfp4GateUpB16Stage {
    unsigned int a_codes[2][64][MG_NVFP4_SROW];
    unsigned int a_scales[2][64];
    unsigned int b_codes[MG_NVFP4_ACT_PIECES][16][MG_NVFP4_SROW];
    unsigned int b_scales[MG_NVFP4_ACT_PIECES][16];
};
struct MgNvfp4GateUpB16Epi {
    float gate[16][68];
    float up[16][68];
};
union MgNvfp4GateUpB16Smem {
    MgNvfp4GateUpB16Stage st[2];
    MgNvfp4GateUpB16Epi epi;
};

extern "C" __global__ void mg_nvfp4_mma_gate_up_b16(const unsigned char* gate_codes, const unsigned char* gate_scales,
                                                    float gate_scale2, const unsigned char* up_codes,
                                                    const unsigned char* up_scales, float up_scale2,
                                                    const unsigned char* act_codes, const unsigned char* act_scales,
                                                    const float* act_gscales, float* gated, unsigned int inter,
                                                    unsigned int cols, unsigned int batch) {
    unsigned int m_tile = blockIdx.x;
    unsigned int n_tiles = (batch + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    __shared__ alignas(16) MgNvfp4GateUpB16Smem smem;
    __shared__ float s_g0[16];
    __shared__ float s_g1[16];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int m_warp = warp >> 1;
    unsigned int is_up = warp & 1u;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 16u) {
        bool live = tid < batch;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tid] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tid + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t piece_code_stride = (size_t)batch * code_row_stride;
    size_t piece_scale_stride = (size_t)batch * scale_row_stride;

    const unsigned char* gc_base = gate_codes + (size_t)(m_tile * 64u) * code_row_stride;
    const unsigned char* gs_base = gate_scales + (size_t)(m_tile * 64u) * scale_row_stride;
    const unsigned char* uc_base = up_codes + (size_t)(m_tile * 64u) * code_row_stride;
    const unsigned char* us_base = up_scales + (size_t)(m_tile * 64u) * scale_row_stride;

    unsigned int am = tid >> 7;
    unsigned int ar = (tid >> 1) & 63u;
    unsigned int ah = tid & 1u;
    const unsigned char* a_row_ptr = ((am == 0u) ? gc_base : uc_base) + (size_t)ar * code_row_stride + ah * 16u;

    unsigned int bp = tid >> 5;
    unsigned int bn_ld = (tid & 31u) >> 1;
    unsigned int bh = tid & 1u;
    bool b_load = (tid < 96u) && (bn_ld < active_n);
    bool b_live = bn_ld < batch;
    const unsigned char* b_row_ptr =
        b_load ? (act_codes + (size_t)bp * piece_code_stride + (size_t)(b_live ? bn_ld : 0u) * code_row_stride +
                  bh * 16u)
               : nullptr;

    unsigned int as_m = tid >> 6;
    unsigned int as_r = tid & 63u;
    bool as_load = tid < 128u;
    const unsigned char* as_ptr = as_load ? (((as_m == 0u) ? gs_base : us_base) + (size_t)as_r * scale_row_stride) : nullptr;

    unsigned int bs_p = (tid >= 128u) ? ((tid - 128u) >> 4) : 0u;
    unsigned int bs_n = (tid - 128u) & 15u;
    bool bs_load = (tid >= 128u && tid < 176u) && (bs_n < active_n);
    bool bs_live = bs_n < batch;
    const unsigned char* bs_ptr =
        bs_load ? (act_scales + (size_t)bs_p * piece_scale_stride + (size_t)(bs_live ? bs_n : 0u) * scale_row_stride)
                : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 32u;
        size_t soff = (size_t)kt * 4u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[am][ar][ah * 4u], a_row_ptr + coff, true);
        if (b_load) {
            mg_cp_async_16(&smem.st[st_idx].b_codes[bp][bn_ld][bh * 4u], b_row_ptr + coff, b_live);
        }
        if (as_load) {
            mg_cp_async_4(&smem.st[st_idx].a_scales[as_m][as_r], as_ptr + soff, true);
        } else if (bs_load) {
            mg_cp_async_4(&smem.st[st_idx].b_scales[bs_p][bs_n], bs_ptr + soff, bs_live);
        }
        mg_cp_async_commit();
    };

    float d_hi[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d_lo[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    unsigned int k_tiles = cols >> 6;
    load_stage(0u, 0u);

    unsigned int r0_smem = m_warp * 16u + g;
    unsigned int r1_smem = r0_smem + 8u;

    for (unsigned int kt = 0u; kt < k_tiles; ++kt) {
        unsigned int cur = kt & 1u;
        if (kt + 1u < k_tiles) {
            load_stage(cur ^ 1u, kt + 1u);
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

        unsigned int a0 = smem.st[cur].a_codes[is_up][r0_smem][t];
        unsigned int a1 = smem.st[cur].a_codes[is_up][r1_smem][t];
        unsigned int a2 = smem.st[cur].a_codes[is_up][r0_smem][4u + t];
        unsigned int a3 = smem.st[cur].a_codes[is_up][r1_smem][4u + t];
        unsigned int sa = (t == 0u) ? smem.st[cur].a_scales[is_up][r0_smem]
                        : ((t == 1u) ? smem.st[cur].a_scales[is_up][r1_smem] : 0u);

#pragma unroll
        for (unsigned int nt = 0u; nt < 2u; ++nt) {
            if (nt < n_tiles) {
                unsigned int bn = nt * 8u + g;
                unsigned int b0 = smem.st[cur].b_codes[0][bn][t];
                unsigned int b1 = smem.st[cur].b_codes[0][bn][4u + t];
                unsigned int sb = (t == 0u) ? smem.st[cur].b_scales[0][bn] : 0u;
                mg_mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1, sa,
                                      sb);

                unsigned int b0_1 = smem.st[cur].b_codes[1][bn][t];
                unsigned int b1_1 = smem.st[cur].b_codes[1][bn][4u + t];
                unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn] : 0u;
                mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_1, b1_1,
                                      sa, sb_1);

                unsigned int b0_2 = smem.st[cur].b_codes[2][bn][t];
                unsigned int b1_2 = smem.st[cur].b_codes[2][bn][4u + t];
                unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn] : 0u;
                mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_2, b1_2,
                                      sa, sb_2);
            }
        }
        __syncthreads();
    }

    float s2 = is_up ? up_scale2 : gate_scale2;
    float (*dst)[68] = is_up ? smem.epi.up : smem.epi.gate;
    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
#pragma unroll
    for (unsigned int nt = 0u; nt < 2u; ++nt) {
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < batch) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                dst[col0][r0_smem] = (d_hi[nt][0] * g0 + d_lo[nt][0] * g1) * s2;
                dst[col0][r1_smem] = (d_hi[nt][2] * g0 + d_lo[nt][2] * g1) * s2;
            }
            if (col1 < batch) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                dst[col1][r0_smem] = (d_hi[nt][1] * g0 + d_lo[nt][1] * g1) * s2;
                dst[col1][r1_smem] = (d_hi[nt][3] * g0 + d_lo[nt][3] * g1) * s2;
            }
        }
    }
    __syncthreads();

    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    unsigned int ln = tid >> 4;
    if (ln < batch) {
        float4 gv = *reinterpret_cast<const float4*>(&smem.epi.gate[ln][r_vec]);
        float4 uv = *reinterpret_cast<const float4*>(&smem.epi.up[ln][r_vec]);
        float4 out_v;
        out_v.x = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
        out_v.y = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
        out_v.z = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
        out_v.w = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
        *reinterpret_cast<float4*>(gated + (size_t)ln * inter + row_base) = out_v;
    }
}

// 64-byte-burst (K_TILE = 128) Blackwell native NVFP4 MMA dense GEMM for `batch <= 16`.
// Every 4 consecutive threads issue 4 contiguous 16-byte `cp.async.cg` loads (64 contiguous bytes
// per weight row = full LPDDR5X cache-line burst, eliminating the 50% sector waste of K_TILE=64).
// Requires `rows % 64 == 0`, `cols % 128 == 0`, and `1 <= batch <= 16`.
// Grid: (rows / 64, 1, 1), Block: (128, 1, 1).
struct MgNvfp4GemmB16K128Stage {
    unsigned int a_codes[64][2 * MG_NVFP4_SROW];
    unsigned int a_scales[64][2];
    unsigned int b_codes[MG_NVFP4_ACT_PIECES][16][2 * MG_NVFP4_SROW];
    unsigned int b_scales[MG_NVFP4_ACT_PIECES][16][2];
};
union MgNvfp4GemmB16K128Smem {
    MgNvfp4GemmB16K128Stage st[2];
    float epi[16][68];
};

extern "C" __global__ void mg_nvfp4_mma_gemm_b16_k128(const unsigned char* w_codes, const unsigned char* w_scales,
                                                      float scale2, const unsigned char* act_codes,
                                                      const unsigned char* act_scales, const float* act_gscales,
                                                      float* y, unsigned int rows, unsigned int cols,
                                                      unsigned int batch) {
    unsigned int m_tile = blockIdx.x;
    unsigned int n_tiles = (batch + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    __shared__ alignas(16) MgNvfp4GemmB16K128Smem smem;
    __shared__ float s_g0[16];
    __shared__ float s_g1[16];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 16u) {
        bool live = tid < batch;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tid] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tid + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t piece_code_stride = (size_t)batch * code_row_stride;
    size_t piece_scale_stride = (size_t)batch * scale_row_stride;

    const unsigned char* wc_base = w_codes + (size_t)(m_tile * 64u) * code_row_stride;
    const unsigned char* ws_base = w_scales + (size_t)(m_tile * 64u) * scale_row_stride;

    // 128 threads = 32 rows x 4 contiguous 16B chunks (64 contiguous bytes/row); 2 passes cover all 64 rows!
    unsigned int ar0 = tid >> 2;
    unsigned int aq = tid & 3u;
    unsigned int a_smem_col = (aq >> 1) * MG_NVFP4_SROW + (aq & 1u) * 4u;
    const unsigned char* a_ptr0 = wc_base + (size_t)ar0 * code_row_stride + aq * 16u;
    const unsigned char* a_ptr1 = wc_base + (size_t)(ar0 + 32u) * code_row_stride + aq * 16u;

    // 64 threads load 16 B-rows x 4 contiguous 16B chunks per piece (3 pieces in 2 passes).
    unsigned int bn0 = (tid & 63u) >> 2;
    unsigned int bq = tid & 3u;
    unsigned int b_smem_col = (bq >> 1) * MG_NVFP4_SROW + (bq & 1u) * 4u;
    unsigned int bp0 = tid >> 6; // 0 or 1
    bool b_in_active = bn0 < active_n;
    bool b_live = bn0 < batch;
    const unsigned char* b_ptr0 =
        act_codes + (size_t)bp0 * piece_code_stride + (size_t)(b_live ? bn0 : 0u) * code_row_stride + bq * 16u;
    const unsigned char* b_ptr2 =
        act_codes + 2u * piece_code_stride + (size_t)(b_live ? bn0 : 0u) * code_row_stride + bq * 16u;

    // Scales: 8 bytes (2 u32s) per row per K=128 tile.
    unsigned int as_r = tid >> 1; // 0..63
    unsigned int as_s = tid & 1u; // 0..1
    const unsigned char* as_ptr = ws_base + (size_t)as_r * scale_row_stride + as_s * 4u;

    unsigned int bs_p = tid >> 5;       // 0, 1, 2 for tid < 96
    unsigned int bs_n = (tid & 31u) >> 1; // 0..15
    unsigned int bs_s = tid & 1u;       // 0..1
    bool bs_load = (tid < 96u) && (bs_n < active_n);
    bool bs_live = bs_n < batch;
    const unsigned char* bs_ptr =
        bs_load ? (act_scales + (size_t)bs_p * piece_scale_stride + (size_t)(bs_live ? bs_n : 0u) * scale_row_stride +
                   bs_s * 4u)
                : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 64u;
        size_t soff = (size_t)kt * 8u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[ar0][a_smem_col], a_ptr0 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[ar0 + 32u][a_smem_col], a_ptr1 + coff, true);
        if (b_in_active) {
            mg_cp_async_16(&smem.st[st_idx].b_codes[bp0][bn0][b_smem_col], b_ptr0 + coff, b_live);
            if (bp0 == 0u) {
                mg_cp_async_16(&smem.st[st_idx].b_codes[2][bn0][b_smem_col], b_ptr2 + coff, b_live);
            }
        }
        mg_cp_async_4(&smem.st[st_idx].a_scales[as_r][as_s], as_ptr + soff, true);
        if (bs_load) {
            mg_cp_async_4(&smem.st[st_idx].b_scales[bs_p][bs_n][bs_s], bs_ptr + soff, bs_live);
        }
        mg_cp_async_commit();
    };

    float d_hi[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d_lo[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    unsigned int k_tiles = cols >> 7;
    load_stage(0u, 0u);

    unsigned int r0_smem = warp * 16u + g;
    unsigned int r1_smem = r0_smem + 8u;

    for (unsigned int kt = 0u; kt < k_tiles; ++kt) {
        unsigned int cur = kt & 1u;
        if (kt + 1u < k_tiles) {
            load_stage(cur ^ 1u, kt + 1u);
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (unsigned int ks = 0u; ks < 2u; ++ks) {
            unsigned int col_off = ks * MG_NVFP4_SROW;
            unsigned int a0 = smem.st[cur].a_codes[r0_smem][col_off + t];
            unsigned int a1 = smem.st[cur].a_codes[r1_smem][col_off + t];
            unsigned int a2 = smem.st[cur].a_codes[r0_smem][col_off + 4u + t];
            unsigned int a3 = smem.st[cur].a_codes[r1_smem][col_off + 4u + t];
            unsigned int sa = (t == 0u) ? smem.st[cur].a_scales[r0_smem][ks]
                            : ((t == 1u) ? smem.st[cur].a_scales[r1_smem][ks] : 0u);

#pragma unroll
            for (unsigned int nt = 0u; nt < 2u; ++nt) {
                if (nt < n_tiles) {
                    unsigned int bn = nt * 8u + g;
                    unsigned int b0 = smem.st[cur].b_codes[0][bn][col_off + t];
                    unsigned int b1 = smem.st[cur].b_codes[0][bn][col_off + 4u + t];
                    unsigned int sb = (t == 0u) ? smem.st[cur].b_scales[0][bn][ks] : 0u;
                    mg_mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1,
                                          sa, sb);

                    unsigned int b0_1 = smem.st[cur].b_codes[1][bn][col_off + t];
                    unsigned int b1_1 = smem.st[cur].b_codes[1][bn][col_off + 4u + t];
                    unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn][ks] : 0u;
                    mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_1,
                                          b1_1, sa, sb_1);

                    unsigned int b0_2 = smem.st[cur].b_codes[2][bn][col_off + t];
                    unsigned int b1_2 = smem.st[cur].b_codes[2][bn][col_off + 4u + t];
                    unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn][ks] : 0u;
                    mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_2,
                                          b1_2, sa, sb_2);
                }
            }
        }
        __syncthreads();
    }

    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
#pragma unroll
    for (unsigned int nt = 0u; nt < 2u; ++nt) {
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < batch) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                smem.epi[col0][r0_smem] = (d_hi[nt][0] * g0 + d_lo[nt][0] * g1) * scale2;
                smem.epi[col0][r1_smem] = (d_hi[nt][2] * g0 + d_lo[nt][2] * g1) * scale2;
            }
            if (col1 < batch) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.epi[col1][r0_smem] = (d_hi[nt][1] * g0 + d_lo[nt][1] * g1) * scale2;
                smem.epi[col1][r1_smem] = (d_hi[nt][3] * g0 + d_lo[nt][3] * g1) * scale2;
            }
        }
    }
    __syncthreads();

    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    for (unsigned int ln = tid >> 4; ln < batch; ln += 8u) {
        float4 out_v = *reinterpret_cast<const float4*>(&smem.epi[ln][r_vec]);
        *reinterpret_cast<float4*>(y + (size_t)ln * rows + row_base) = out_v;
    }
}

// 64-byte-burst (K_TILE = 128) fused gate + up + SwiGLU for `batch <= 16`.
// Requires `inter % 64 == 0`, `cols % 128 == 0`, `1 <= batch <= 16`.
// Grid: (inter / 64, 1, 1), Block: (256, 1, 1).
struct MgNvfp4GateUpB16K128Stage {
    unsigned int a_codes[2][64][2 * MG_NVFP4_SROW];
    unsigned int a_scales[2][64][2];
    unsigned int b_codes[MG_NVFP4_ACT_PIECES][16][2 * MG_NVFP4_SROW];
    unsigned int b_scales[MG_NVFP4_ACT_PIECES][16][2];
};
union MgNvfp4GateUpB16K128Smem {
    MgNvfp4GateUpB16K128Stage st[2];
    MgNvfp4GateUpB16Epi epi;
};

extern "C" __global__ void mg_nvfp4_mma_gate_up_b16_k128(const unsigned char* gate_codes,
                                                         const unsigned char* gate_scales, float gate_scale2,
                                                         const unsigned char* up_codes, const unsigned char* up_scales,
                                                         float up_scale2, const unsigned char* act_codes,
                                                         const unsigned char* act_scales, const float* act_gscales,
                                                         float* gated, unsigned int inter, unsigned int cols,
                                                         unsigned int batch) {
    unsigned int m_tile = blockIdx.x;
    unsigned int n_tiles = (batch + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    __shared__ alignas(16) MgNvfp4GateUpB16K128Smem smem;
    __shared__ float s_g0[16];
    __shared__ float s_g1[16];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int m_warp = warp >> 1;
    unsigned int is_up = warp & 1u;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 16u) {
        bool live = tid < batch;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tid] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tid + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t piece_code_stride = (size_t)batch * code_row_stride;
    size_t piece_scale_stride = (size_t)batch * scale_row_stride;

    const unsigned char* gc_base = gate_codes + (size_t)(m_tile * 64u) * code_row_stride;
    const unsigned char* gs_base = gate_scales + (size_t)(m_tile * 64u) * scale_row_stride;
    const unsigned char* uc_base = up_codes + (size_t)(m_tile * 64u) * code_row_stride;
    const unsigned char* us_base = up_scales + (size_t)(m_tile * 64u) * scale_row_stride;

    // 256 threads = 64 rows x 4 contiguous 16B chunks (64 bytes/row), once for gate and once for up!
    unsigned int ar = tid >> 2;
    unsigned int aq = tid & 3u;
    unsigned int a_smem_col = (aq >> 1) * MG_NVFP4_SROW + (aq & 1u) * 4u;
    const unsigned char* g_ptr = gc_base + (size_t)ar * code_row_stride + aq * 16u;
    const unsigned char* u_ptr = uc_base + (size_t)ar * code_row_stride + aq * 16u;

    // First 192 threads load 3 pieces x 16 rows x 4 contiguous 16B chunks!
    unsigned int bp = tid >> 6;         // 0, 1, 2 for tid < 192
    unsigned int bn_ld = (tid & 63u) >> 2; // 0..15
    unsigned int bq = tid & 3u;
    unsigned int b_smem_col = (bq >> 1) * MG_NVFP4_SROW + (bq & 1u) * 4u;
    bool b_load = (tid < 192u) && (bn_ld < active_n);
    bool b_live = bn_ld < batch;
    const unsigned char* b_ptr =
        b_load ? (act_codes + (size_t)bp * piece_code_stride + (size_t)(b_live ? bn_ld : 0u) * code_row_stride +
                  bq * 16u)
               : nullptr;

    // 256 threads load all 2 * 64 * 2 = 256 A-scale u32s!
    unsigned int as_m = tid >> 7;        // 0 or 1
    unsigned int as_r = (tid & 127u) >> 1; // 0..63
    unsigned int as_s = tid & 1u;        // 0..1
    const unsigned char* as_ptr = ((as_m == 0u) ? gs_base : us_base) + (size_t)as_r * scale_row_stride + as_s * 4u;

    // First 96 threads load 3 * 16 * 2 = 96 B-scale u32s!
    unsigned int bs_p = tid >> 5;
    unsigned int bs_n = (tid & 31u) >> 1;
    unsigned int bs_s = tid & 1u;
    bool bs_load = (tid < 96u) && (bs_n < active_n);
    bool bs_live = bs_n < batch;
    const unsigned char* bs_ptr =
        bs_load ? (act_scales + (size_t)bs_p * piece_scale_stride + (size_t)(bs_live ? bs_n : 0u) * scale_row_stride +
                   bs_s * 4u)
                : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 64u;
        size_t soff = (size_t)kt * 8u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[0][ar][a_smem_col], g_ptr + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[1][ar][a_smem_col], u_ptr + coff, true);
        if (b_load) {
            mg_cp_async_16(&smem.st[st_idx].b_codes[bp][bn_ld][b_smem_col], b_ptr + coff, b_live);
        }
        mg_cp_async_4(&smem.st[st_idx].a_scales[as_m][as_r][as_s], as_ptr + soff, true);
        if (bs_load) {
            mg_cp_async_4(&smem.st[st_idx].b_scales[bs_p][bs_n][bs_s], bs_ptr + soff, bs_live);
        }
        mg_cp_async_commit();
    };

    float d_hi[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d_lo[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    unsigned int k_tiles = cols >> 7;
    load_stage(0u, 0u);

    unsigned int r0_smem = m_warp * 16u + g;
    unsigned int r1_smem = r0_smem + 8u;

    for (unsigned int kt = 0u; kt < k_tiles; ++kt) {
        unsigned int cur = kt & 1u;
        if (kt + 1u < k_tiles) {
            load_stage(cur ^ 1u, kt + 1u);
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (unsigned int ks = 0u; ks < 2u; ++ks) {
            unsigned int col_off = ks * MG_NVFP4_SROW;
            unsigned int a0 = smem.st[cur].a_codes[is_up][r0_smem][col_off + t];
            unsigned int a1 = smem.st[cur].a_codes[is_up][r1_smem][col_off + t];
            unsigned int a2 = smem.st[cur].a_codes[is_up][r0_smem][col_off + 4u + t];
            unsigned int a3 = smem.st[cur].a_codes[is_up][r1_smem][col_off + 4u + t];
            unsigned int sa = (t == 0u) ? smem.st[cur].a_scales[is_up][r0_smem][ks]
                            : ((t == 1u) ? smem.st[cur].a_scales[is_up][r1_smem][ks] : 0u);

#pragma unroll
            for (unsigned int nt = 0u; nt < 2u; ++nt) {
                if (nt < n_tiles) {
                    unsigned int bn = nt * 8u + g;
                    unsigned int b0 = smem.st[cur].b_codes[0][bn][col_off + t];
                    unsigned int b1 = smem.st[cur].b_codes[0][bn][col_off + 4u + t];
                    unsigned int sb = (t == 0u) ? smem.st[cur].b_scales[0][bn][ks] : 0u;
                    mg_mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1,
                                          sa, sb);

                    unsigned int b0_1 = smem.st[cur].b_codes[1][bn][col_off + t];
                    unsigned int b1_1 = smem.st[cur].b_codes[1][bn][col_off + 4u + t];
                    unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn][ks] : 0u;
                    mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_1,
                                          b1_1, sa, sb_1);

                    unsigned int b0_2 = smem.st[cur].b_codes[2][bn][col_off + t];
                    unsigned int b1_2 = smem.st[cur].b_codes[2][bn][col_off + 4u + t];
                    unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn][ks] : 0u;
                    mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_2,
                                          b1_2, sa, sb_2);
                }
            }
        }
        __syncthreads();
    }

    float s2 = is_up ? up_scale2 : gate_scale2;
    float (*dst)[68] = is_up ? smem.epi.up : smem.epi.gate;
    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
#pragma unroll
    for (unsigned int nt = 0u; nt < 2u; ++nt) {
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < batch) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                dst[col0][r0_smem] = (d_hi[nt][0] * g0 + d_lo[nt][0] * g1) * s2;
                dst[col0][r1_smem] = (d_hi[nt][2] * g0 + d_lo[nt][2] * g1) * s2;
            }
            if (col1 < batch) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                dst[col1][r0_smem] = (d_hi[nt][1] * g0 + d_lo[nt][1] * g1) * s2;
                dst[col1][r1_smem] = (d_hi[nt][3] * g0 + d_lo[nt][3] * g1) * s2;
            }
        }
    }
    __syncthreads();

    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    unsigned int ln = tid >> 4;
    if (ln < batch) {
        float4 gv = *reinterpret_cast<const float4*>(&smem.epi.gate[ln][r_vec]);
        float4 uv = *reinterpret_cast<const float4*>(&smem.epi.up[ln][r_vec]);
        float4 out_v;
        out_v.x = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
        out_v.y = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
        out_v.z = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
        out_v.w = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
        *reinterpret_cast<float4*>(gated + (size_t)ln * inter + row_base) = out_v;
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

// 2-stage deterministic GPU argmax over `batch` rows of length `n` (ties break to lowest index).
// Stage 1: Grid (n_blocks, batch, 1), Block (256, 1, 1).
extern "C" __global__ void mg_argmax_stage1(const float* x, float* block_vals, unsigned int* block_ids,
                                            unsigned int n) {
    __shared__ float s_val[8];
    __shared__ unsigned int s_id[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int stride = gridDim.x * 256u;
    unsigned int row = blockIdx.y;
    const float* xrow = x + (size_t)row * n;

    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0xffffffffu;
    for (unsigned int i = blockIdx.x * 256u + tid; i < n; i += stride) {
        float v = xrow[i];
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
        size_t out_off = (size_t)row * gridDim.x + blockIdx.x;
        block_vals[out_off] = bv;
        block_ids[out_off] = bi;
    }
}

// Stage 2: Grid (1, batch, 1), Block (256, 1, 1). Reduces `n_blocks <= 256` per row into `out_id[row]`.
extern "C" __global__ void mg_argmax_stage2(const float* block_vals, const unsigned int* block_ids,
                                            unsigned int* out_id, unsigned int n_blocks) {
    __shared__ float s_val[8];
    __shared__ unsigned int s_id[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int row = blockIdx.y;
    size_t base = (size_t)row * n_blocks;
    float best_v = (tid < n_blocks) ? block_vals[base + tid] : -3.402823466e+38f;
    unsigned int best_i = (tid < n_blocks) ? block_ids[base + tid] : 0xffffffffu;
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
        out_id[row] = bi;
    }
}

// In-place `output_multiplier` and optional `softcap * tanh((x * out_mult) / softcap)` on `[n]` floats.
// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_scale_softcap_batch(float* x, unsigned int n, float out_mult, float softcap) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] * out_mult;
        x[i] = (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
    }
}

// FlashDecoding split-K stage 1 for BF16 ring GQA attention.
// Splits `[start, seq_len)` across `num_splits` warps per `(head, batch_item)`.
// Grid: (n_heads, batch, num_splits), Block: (32, 1, 1). Requires `head_dim <= 128`.
extern "C" __global__ void mg_attn_ring_gated_split(const float* q, const unsigned short* k_ring,
                                                    const unsigned short* v_ring, float* part_m, float* part_l,
                                                    float* part_o, unsigned int n_heads, unsigned int n_kv,
                                                    unsigned int head_dim, unsigned int kv_cap, unsigned int start_pos,
                                                    unsigned int window, unsigned int num_splits) {
    unsigned int h = blockIdx.x;
    unsigned int b = blockIdx.y;
    unsigned int split = blockIdx.z;
    unsigned int lane = threadIdx.x;
    unsigned int kvh = h / (n_heads / n_kv);
    size_t q_off = ((size_t)b * n_heads + h) * head_dim;

    unsigned int seq_len = start_pos + b + 1u;
    unsigned int start = (window == 0u || seq_len <= window) ? 0u : (seq_len - window);
    unsigned int kv_len = seq_len - start;
    unsigned int chunk = (kv_len + num_splits - 1u) / num_splits;
    unsigned int t_begin = start + split * chunk;
    unsigned int t_end = t_begin + chunk;
    if (t_end > seq_len) t_end = seq_len;

    size_t part_idx = ((size_t)b * n_heads + h) * num_splits + split;
    if (t_begin >= t_end) {
        if (lane == 0u) {
            part_m[part_idx] = -3.402823466e+38f;
            part_l[part_idx] = 0.0f;
        }
        return;
    }

    float qreg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int d = lane + (unsigned int)i * 32u;
        qreg[i] = (d < head_dim) ? q[q_off + d] : 0.0f;
    }

    float inv_sqrt_hd = rsqrtf((float)head_dim);
    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    size_t kv_stride = (size_t)n_kv * head_dim;
    size_t head_off = (size_t)kvh * head_dim;

    for (unsigned int t = t_begin; t < t_end; ++t) {
        unsigned int slot = t % kv_cap;
        const unsigned short* k_row = k_ring + (size_t)slot * kv_stride + head_off;
        const unsigned short* v_row = v_ring + (size_t)slot * kv_stride + head_off;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int d = lane + (unsigned int)i * 32u;
            if (d < head_dim) dot += qreg[i] * mg_bf16_to_f32(k_row[d]);
        }
        float score = mg_warp_sum(dot) * inv_sqrt_hd;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int d = lane + (unsigned int)i * 32u;
            if (d < head_dim) acc[i] = acc[i] * alpha + p * mg_bf16_to_f32(v_row[d]);
        }
        m_w = m_new;
    }

    if (lane == 0u) {
        part_m[part_idx] = m_w;
        part_l[part_idx] = l_w;
    }
    float* po = part_o + part_idx * head_dim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int d = lane + (unsigned int)i * 32u;
        if (d < head_dim) po[d] = acc[i];
    }
}

// FlashDecoding split-K stage 2 + fused sigmoid attention gate.
// Grid: (n_heads, batch, 1), Block: (128, 1, 1). Requires `head_dim <= 128`.
extern "C" __global__ void mg_attn_ring_gated_reduce(const float* part_m, const float* part_l, const float* part_o,
                                                     const float* attn_gate, float* out, unsigned int n_heads,
                                                     unsigned int head_dim, unsigned int num_splits) {
    unsigned int h = blockIdx.x;
    unsigned int b = blockIdx.y;
    unsigned int tid = threadIdx.x;
    if (tid >= head_dim) return;

    size_t base = ((size_t)b * n_heads + h) * num_splits;
    float m_all = -3.402823466e+38f;
    for (unsigned int s = 0u; s < num_splits; ++s) {
        if (part_l[base + s] > 0.0f) m_all = fmaxf(m_all, part_m[base + s]);
    }
    float l_all = 0.0f;
    float val = 0.0f;
    for (unsigned int s = 0u; s < num_splits; ++s) {
        float ls = part_l[base + s];
        if (ls > 0.0f) {
            float sc = expf(part_m[base + s] - m_all);
            l_all += ls * sc;
            val += part_o[(base + s) * head_dim + tid] * sc;
        }
    }
    size_t q_off = ((size_t)b * n_heads + h) * head_dim;
    float g = attn_gate[q_off + tid];
    out[q_off + tid] = (val / l_all) / (1.0f + expf(-g));
}

// DFlash-2 sliding-window GQA attention over `[K_ring(ctx_start..pos), K_draft(0..draft_len)]`
// supporting both non-causal (`is_causal == 0`, `draft_len = block_size`) and causal (`is_causal == 1`).
// Uses 4 warps per `(head, draft_slot)`.
// Grid: (heads, block_size, 1), Block: (128, 1, 1). Requires `head_dim <= 128`.
extern "C" __global__ void mg_dflash2_attend(const float* q, const unsigned short* k_ring,
                                             const unsigned short* v_ring, const float* k_draft, const float* v_draft,
                                             float* out, unsigned int heads, unsigned int kv_heads,
                                             unsigned int head_dim, unsigned int window, unsigned int pos,
                                             unsigned int block_size, unsigned int is_causal) {
    __shared__ float q_sh[128];
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][128];

    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int kvh = head / (heads / kv_heads);
    size_t q_off = ((size_t)t * heads + head) * head_dim;

    if (tid < head_dim) q_sh[tid] = q[q_off + tid];
    __syncthreads();

    unsigned int q_pos = pos + t;
    unsigned int ctx_start = (q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    if (ctx_start > pos) ctx_start = pos;
    unsigned int ctx_len = pos - ctx_start;
    unsigned int draft_len = is_causal ? (t + 1u) : block_size;
    unsigned int total_len = ctx_len + draft_len;

    float inv_sqrt_hd = rsqrtf((float)head_dim);
    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    size_t kv_stride = (size_t)kv_heads * head_dim;
    size_t head_off = (size_t)kvh * head_dim;

    for (unsigned int idx = warp; idx < total_len; idx += 4u) {
        float dot = 0.0f;
        if (idx < ctx_len) {
            unsigned int slot = (ctx_start + idx) % window;
            const unsigned short* k_row = k_ring + (size_t)slot * kv_stride + head_off;
            const unsigned short* v_row = v_ring + (size_t)slot * kv_stride + head_off;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned int d = lane + (unsigned int)i * 32u;
                if (d < head_dim) dot += q_sh[d] * mg_bf16_to_f32(k_row[d]);
            }
            float score = mg_warp_sum(dot) * inv_sqrt_hd;
            float m_new = fmaxf(m_w, score);
            float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_w = l_w * alpha + p;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned int d = lane + (unsigned int)i * 32u;
                if (d < head_dim) acc[i] = acc[i] * alpha + p * mg_bf16_to_f32(v_row[d]);
            }
            m_w = m_new;
        } else {
            unsigned int j = idx - ctx_len;
            const float* k_row = k_draft + (size_t)j * kv_stride + head_off;
            const float* v_row = v_draft + (size_t)j * kv_stride + head_off;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned int d = lane + (unsigned int)i * 32u;
                if (d < head_dim) dot += q_sh[d] * k_row[d];
            }
            float score = mg_warp_sum(dot) * inv_sqrt_hd;
            float m_new = fmaxf(m_w, score);
            float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_w = l_w * alpha + p;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unsigned int d = lane + (unsigned int)i * 32u;
                if (d < head_dim) acc[i] = acc[i] * alpha + p * v_row[d];
            }
            m_w = m_new;
        }
    }

    if (lane == 0u) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned int d = lane + (unsigned int)i * 32u;
        if (d < head_dim) s_acc[warp][d] = acc[i];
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
                float sc = expf(s_m[w] - m_all);
                l_all += s_l[w] * sc;
                val += s_acc[w][tid] * sc;
            }
        }
        out[q_off + tid] = val / l_all;
    }
}

// --- Unit-global-scale NVFP4 global KV cache (`1x16` E2M1 blocks + E4M3 scales, scale2 = 1.0) ---

__device__ __forceinline__ unsigned char mg_f32_to_ue4m3_rn(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 448.0f) return 0x7eu;
    unsigned int bits = __float_as_uint(x);
    int exp = (int)((bits >> 23) & 0xffu) - 127;
    unsigned int frac = bits & 0x7fffffu;
    if (exp < -6) {
        // Subnormal E4M3: step = 2^-9, 3 mantissa bits (0..7).
        float scaled = x * 512.0f;
        unsigned int q = (unsigned int)__float2uint_rn(scaled);
        if (q >= 8u) return 0x08u;
        return (unsigned char)q;
    }
    int e4 = exp + 7;
    unsigned int m3 = frac >> 20;
    unsigned int rem = frac & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        m3 += 1u;
        if (m3 == 8u) {
            m3 = 0u;
            e4 += 1;
        }
    }
    if (e4 >= 15 && m3 >= 7u) return 0x7eu;
    return (unsigned char)(((unsigned int)e4 << 3) | m3);
}

__device__ __forceinline__ unsigned char mg_f32_to_e2m1_rn(float v) {
    unsigned int sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    unsigned int c;
    if (a <= 0.25f) c = 0u;
    else if (a < 0.75f) c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a < 1.75f) c = 3u;
    else if (a <= 2.5f) c = 4u;
    else if (a < 3.5f) c = 5u;
    else if (a <= 5.0f) c = 6u;
    else c = 7u;
    return (unsigned char)(sign | c);
}

// Weightless Q/K RMSNorm (+ qk_scale on Q), optional RoPE, and unit-global-scale NVFP4 K/V write
// (`1x16` blocks, E4M3 block scales, global scale 1.0, amax floor `6 * 2^-9`).
// Grid: (n_heads + n_kv, batch, 1), Block: (128, 1, 1). Requires `head_dim <= 128` and `head_dim % 16 == 0`.
extern "C" __global__ void mg_qk_norm_rope_kv_write_nvfp4(float* q, const float* k, const float* v,
                                                          unsigned char* k_codes, unsigned char* k_scales,
                                                          unsigned char* v_codes, unsigned char* v_scales,
                                                          unsigned int n_heads, unsigned int n_kv,
                                                          unsigned int head_dim, float eps, float qk_scale,
                                                          float rope_theta, unsigned int start_pos,
                                                          unsigned int kv_cap) {
    __shared__ float buf[128];
    __shared__ float k_out[128];
    __shared__ float v_out[128];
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
            v_out[tid] = v[((size_t)b * n_kv + kvh) * head_dim + tid];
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
            k_out[tid] = out_v;
        }
    }
    if (is_q) return;
    __syncthreads();

    // 1 thread per 16-element block quantizes both K and V for this KV head.
    unsigned int blocks = head_dim >> 4;
    if (tid < blocks) {
        unsigned int kvh = h_idx - n_heads;
        unsigned int slot = pos % kv_cap;
        size_t head_code_off = ((size_t)slot * n_kv + kvh) * (head_dim >> 1) + (size_t)tid * 8u;
        size_t head_scale_off = ((size_t)slot * n_kv + kvh) * blocks + tid;
        const float floor_v = 6.0f * (1.0f / 512.0f);

        // Quantize K block
        float kamax = floor_v;
#pragma unroll
        for (int i = 0; i < 16; ++i) kamax = fmaxf(kamax, fabsf(k_out[tid * 16u + i]));
        unsigned char ks_byte = mg_f32_to_ue4m3_rn(kamax / 6.0f);
        k_scales[head_scale_off] = ks_byte;
        float kinv = 1.0f / mg_decode_e4m3(ks_byte);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned char lo = mg_f32_to_e2m1_rn(fminf(fmaxf(k_out[tid * 16u + 2 * i] * kinv, -6.0f), 6.0f));
            unsigned char hi = mg_f32_to_e2m1_rn(fminf(fmaxf(k_out[tid * 16u + 2 * i + 1] * kinv, -6.0f), 6.0f));
            k_codes[head_code_off + i] = (unsigned char)((hi << 4) | lo);
        }

        // Quantize V block
        float vamax = floor_v;
#pragma unroll
        for (int i = 0; i < 16; ++i) vamax = fmaxf(vamax, fabsf(v_out[tid * 16u + i]));
        unsigned char vs_byte = mg_f32_to_ue4m3_rn(vamax / 6.0f);
        v_scales[head_scale_off] = vs_byte;
        float vinv = 1.0f / mg_decode_e4m3(vs_byte);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned char lo = mg_f32_to_e2m1_rn(fminf(fmaxf(v_out[tid * 16u + 2 * i] * vinv, -6.0f), 6.0f));
            unsigned char hi = mg_f32_to_e2m1_rn(fminf(fmaxf(v_out[tid * 16u + 2 * i + 1] * vinv, -6.0f), 6.0f));
            v_codes[head_code_off + i] = (unsigned char)((hi << 4) | lo);
        }
    }
}

// Causal GQA over unit-global-scale NVFP4 K/V cache + fused sigmoid output gating (`kv_len < 512`).
// Lane `l` covers 4 contiguous elements `d0 = l * 4 .. l * 4 + 3` inside 16-element block `l >> 2`.
// Grid: (n_heads, batch, 1), Block: (128, 1, 1). Requires `head_dim <= 128` and `head_dim % 16 == 0`.
extern "C" __global__ void mg_attn_ring_gated_nvfp4(const float* q, const unsigned char* k_codes,
                                                    const unsigned char* k_scales, const unsigned char* v_codes,
                                                    const unsigned char* v_scales, const float* attn_gate, float* out,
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
    size_t q_off = ((size_t)b * n_heads + h) * head_dim;

    if (tid < head_dim) q_sh[tid] = q[q_off + tid];
    __syncthreads();

    unsigned int seq_len = start_pos + b + 1u;
    unsigned int start = (window == 0u || seq_len <= window) ? 0u : (seq_len - window);
    float inv_sqrt_hd = rsqrtf((float)head_dim);

    unsigned int d0 = lane * 4u;
    bool active = d0 < head_dim;
    float q0 = active ? q_sh[d0] : 0.0f;
    float q1 = active ? q_sh[d0 + 1u] : 0.0f;
    float q2 = active ? q_sh[d0 + 2u] : 0.0f;
    float q3 = active ? q_sh[d0 + 3u] : 0.0f;

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    size_t code_stride = (size_t)n_kv * (head_dim >> 1);
    size_t scale_stride = (size_t)n_kv * (head_dim >> 4);
    size_t head_code_off = (size_t)kvh * (head_dim >> 1) + (size_t)lane * 2u;
    size_t head_scale_off = (size_t)kvh * (head_dim >> 4) + (size_t)(lane >> 2);

    for (unsigned int t = start + warp; t < seq_len; t += 4u) {
        unsigned int slot = t % kv_cap;
        float dot = 0.0f;
        if (active) {
            size_t coff = (size_t)slot * code_stride + head_code_off;
            size_t soff = (size_t)slot * scale_stride + head_scale_off;
            float ks = mg_decode_e4m3(k_scales[soff]);
            float2 kp0 = mg_decode_e2m1x2(k_codes[coff]);
            float2 kp1 = mg_decode_e2m1x2(k_codes[coff + 1u]);
            dot = (q0 * kp0.x + q1 * kp0.y + q2 * kp1.x + q3 * kp1.y) * ks;
        }
        float score = mg_warp_sum(dot) * inv_sqrt_hd;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        if (active) {
            size_t coff = (size_t)slot * code_stride + head_code_off;
            size_t soff = (size_t)slot * scale_stride + head_scale_off;
            float vs = mg_decode_e4m3(v_scales[soff]) * p;
            float2 vp0 = mg_decode_e2m1x2(v_codes[coff]);
            float2 vp1 = mg_decode_e2m1x2(v_codes[coff + 1u]);
            a0 = a0 * alpha + vp0.x * vs;
            a1 = a1 * alpha + vp0.y * vs;
            a2 = a2 * alpha + vp1.x * vs;
            a3 = a3 * alpha + vp1.y * vs;
        }
        m_w = m_new;
    }

    if (lane == 0u) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    if (active) {
        s_acc[warp][d0] = a0;
        s_acc[warp][d0 + 1u] = a1;
        s_acc[warp][d0 + 2u] = a2;
        s_acc[warp][d0 + 3u] = a3;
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
                float sc = expf(s_m[w] - m_all);
                l_all += s_l[w] * sc;
                val += s_acc[w][tid] * sc;
            }
        }
        float g = attn_gate[q_off + tid];
        out[q_off + tid] = (val / l_all) / (1.0f + expf(-g));
    }
}

// FlashDecoding split-K stage 1 over unit-global-scale NVFP4 K/V cache (reuses `mg_attn_ring_gated_reduce`).
// Grid: (n_heads, batch, num_splits), Block: (32, 1, 1). Requires `head_dim <= 128` and `head_dim % 16 == 0`.
extern "C" __global__ void mg_attn_ring_gated_nvfp4_split(const float* q, const unsigned char* k_codes,
                                                          const unsigned char* k_scales, const unsigned char* v_codes,
                                                          const unsigned char* v_scales, float* part_m, float* part_l,
                                                          float* part_o, unsigned int n_heads, unsigned int n_kv,
                                                          unsigned int head_dim, unsigned int kv_cap,
                                                          unsigned int start_pos, unsigned int window,
                                                          unsigned int num_splits) {
    unsigned int h = blockIdx.x;
    unsigned int b = blockIdx.y;
    unsigned int split = blockIdx.z;
    unsigned int lane = threadIdx.x;
    unsigned int kvh = h / (n_heads / n_kv);
    size_t q_off = ((size_t)b * n_heads + h) * head_dim;

    unsigned int seq_len = start_pos + b + 1u;
    unsigned int start = (window == 0u || seq_len <= window) ? 0u : (seq_len - window);
    unsigned int kv_len = seq_len - start;
    unsigned int chunk = (kv_len + num_splits - 1u) / num_splits;
    unsigned int t_begin = start + split * chunk;
    unsigned int t_end = t_begin + chunk;
    if (t_end > seq_len) t_end = seq_len;

    size_t part_idx = ((size_t)b * n_heads + h) * num_splits + split;
    if (t_begin >= t_end) {
        if (lane == 0u) {
            part_m[part_idx] = -3.402823466e+38f;
            part_l[part_idx] = 0.0f;
        }
        return;
    }

    unsigned int d0 = lane * 4u;
    bool active = d0 < head_dim;
    float q0 = active ? q[q_off + d0] : 0.0f;
    float q1 = active ? q[q_off + d0 + 1u] : 0.0f;
    float q2 = active ? q[q_off + d0 + 2u] : 0.0f;
    float q3 = active ? q[q_off + d0 + 3u] : 0.0f;

    float inv_sqrt_hd = rsqrtf((float)head_dim);
    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    size_t code_stride = (size_t)n_kv * (head_dim >> 1);
    size_t scale_stride = (size_t)n_kv * (head_dim >> 4);
    size_t head_code_off = (size_t)kvh * (head_dim >> 1) + (size_t)lane * 2u;
    size_t head_scale_off = (size_t)kvh * (head_dim >> 4) + (size_t)(lane >> 2);

    for (unsigned int t = t_begin; t < t_end; ++t) {
        unsigned int slot = t % kv_cap;
        float dot = 0.0f;
        if (active) {
            size_t coff = (size_t)slot * code_stride + head_code_off;
            size_t soff = (size_t)slot * scale_stride + head_scale_off;
            float ks = mg_decode_e4m3(k_scales[soff]);
            float2 kp0 = mg_decode_e2m1x2(k_codes[coff]);
            float2 kp1 = mg_decode_e2m1x2(k_codes[coff + 1u]);
            dot = (q0 * kp0.x + q1 * kp0.y + q2 * kp1.x + q3 * kp1.y) * ks;
        }
        float score = mg_warp_sum(dot) * inv_sqrt_hd;
        float m_new = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        if (active) {
            size_t coff = (size_t)slot * code_stride + head_code_off;
            size_t soff = (size_t)slot * scale_stride + head_scale_off;
            float vs = mg_decode_e4m3(v_scales[soff]) * p;
            float2 vp0 = mg_decode_e2m1x2(v_codes[coff]);
            float2 vp1 = mg_decode_e2m1x2(v_codes[coff + 1u]);
            a0 = a0 * alpha + vp0.x * vs;
            a1 = a1 * alpha + vp0.y * vs;
            a2 = a2 * alpha + vp1.x * vs;
            a3 = a3 * alpha + vp1.y * vs;
        }
        m_w = m_new;
    }

    if (lane == 0u) {
        part_m[part_idx] = m_w;
        part_l[part_idx] = l_w;
    }
    if (active) {
        float* po = part_o + part_idx * head_dim;
        po[d0] = a0;
        po[d0 + 1u] = a1;
        po[d0 + 2u] = a2;
        po[d0 + 3u] = a3;
    }
}

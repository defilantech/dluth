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

// Core warp-per-row B=1 W4A16 NVFP4 GEMV using 128-bit (uint4 = 32 weights = 2 blocks) coalesced loads
// and paired sm_121a E4M3x2 scale decodes.
__device__ __forceinline__ float mg_nvfp4_gemv_b1_row(const unsigned char* codes, const unsigned char* scales,
                                                      const float* x, unsigned int row, unsigned int cols,
                                                      unsigned int lane) {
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
    return mg_warp_sum(acc);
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

    float sum = mg_nvfp4_gemv_b1_row(codes, scales, x, row, cols, lane);
    if (lane == 0u) {
        y[row] = sum * scale2;
    }
}

// Fused B=1 W4A16 NVFP4 Q + K + V + attn_gate GEMV over concatenated `[q, k, v, gate]` weights.
// Each segment keeps its own `weight_scale_2` and writes directly into `y_q, y_k, y_v, y_g`.
// Grid: (ceil((2 * q_dim + 2 * kv_dim) / 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_nvfp4_gemv_b1_qkvg(const unsigned char* codes, const unsigned char* scales,
                                                 float q_scale2, float k_scale2, float v_scale2, float g_scale2,
                                                 const float* x, float* y_q, float* y_k, float* y_v, float* y_g,
                                                 unsigned int q_dim, unsigned int kv_dim, unsigned int cols) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row = blockIdx.x * 8u + warp;
    unsigned int total_rows = 2u * q_dim + 2u * kv_dim;
    if (row >= total_rows) return;

    float sum = mg_nvfp4_gemv_b1_row(codes, scales, x, row, cols, lane);
    if (lane == 0u) {
        if (row < q_dim) {
            y_q[row] = sum * q_scale2;
        } else if (row < q_dim + kv_dim) {
            y_k[row - q_dim] = sum * k_scale2;
        } else if (row < q_dim + 2u * kv_dim) {
            y_v[row - (q_dim + kv_dim)] = sum * v_scale2;
        } else {
            y_g[row - (q_dim + 2u * kv_dim)] = sum * g_scale2;
        }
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

// Single-pass 2-row/warp (16 rows/CTA) TILE_B = 16 BF16 GEMM using 16-byte `uint4` (8 BF16s/lane)
// coalesced loads so `2 <= batch <= 16` (e.g. DFlash-2 conv projections) reads BF16 weights once
// and reuses every activation `__ldg` across 2 output rows.
// Requires `cols % 8 == 0` and `1 <= batch <= 16`. Grid: (ceil(rows / 16), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_bf16_gemm_b16(const unsigned short* __restrict__ w, const float* __restrict__ x,
                                            float* __restrict__ y, unsigned int rows, unsigned int cols,
                                            unsigned int batch) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row0 = blockIdx.x * 16u + warp * 2u;
    if (row0 >= rows) return;
    unsigned int row1 = row0 + 1u;
    bool has1 = row1 < rows;

    float acc0[16];
    float acc1[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    unsigned int chunks = cols >> 3;
    const uint4* w4_0 = reinterpret_cast<const uint4*>(w + (size_t)row0 * cols);
    const uint4* w4_1 = has1 ? reinterpret_cast<const uint4*>(w + (size_t)row1 * cols) : w4_0;
    for (unsigned int k = lane; k < chunks; k += 32u) {
        uint4 v0 = w4_0[k];
        float a0 = mg_bf16_to_f32((unsigned short)(v0.x & 0xffffu));
        float a1 = mg_bf16_to_f32((unsigned short)(v0.x >> 16));
        float a2 = mg_bf16_to_f32((unsigned short)(v0.y & 0xffffu));
        float a3 = mg_bf16_to_f32((unsigned short)(v0.y >> 16));
        float a4 = mg_bf16_to_f32((unsigned short)(v0.z & 0xffffu));
        float a5 = mg_bf16_to_f32((unsigned short)(v0.z >> 16));
        float a6 = mg_bf16_to_f32((unsigned short)(v0.w & 0xffffu));
        float a7 = mg_bf16_to_f32((unsigned short)(v0.w >> 16));

        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
        if (has1) {
            uint4 v1 = w4_1[k];
            b0 = mg_bf16_to_f32((unsigned short)(v1.x & 0xffffu));
            b1 = mg_bf16_to_f32((unsigned short)(v1.x >> 16));
            b2 = mg_bf16_to_f32((unsigned short)(v1.y & 0xffffu));
            b3 = mg_bf16_to_f32((unsigned short)(v1.y >> 16));
            b4 = mg_bf16_to_f32((unsigned short)(v1.z & 0xffffu));
            b5 = mg_bf16_to_f32((unsigned short)(v1.z >> 16));
            b6 = mg_bf16_to_f32((unsigned short)(v1.w & 0xffffu));
            b7 = mg_bf16_to_f32((unsigned short)(v1.w >> 16));
        }
        const float* xk = x + k * 8u;
#pragma unroll
        for (unsigned int b = 0u; b < 16u; ++b) {
            if (b < batch) {
                const float4* xb = reinterpret_cast<const float4*>(xk + (size_t)b * cols);
                float4 f0 = __ldg(&xb[0]);
                float4 f1 = __ldg(&xb[1]);
                acc0[b] += (a0 * f0.x + a1 * f0.y + a2 * f0.z + a3 * f0.w) +
                           (a4 * f1.x + a5 * f1.y + a6 * f1.z + a7 * f1.w);
                if (has1) {
                    acc1[b] += (b0 * f0.x + b1 * f0.y + b2 * f0.z + b3 * f0.w) +
                               (b4 * f1.x + b5 * f1.y + b6 * f1.z + b7 * f1.w);
                }
            }
        }
    }
#pragma unroll
    for (unsigned int b = 0u; b < 16u; ++b) {
        if (b < batch) {
            float sum0 = mg_warp_sum(acc0[b]);
            if (lane == 0u) {
                y[(size_t)b * rows + row0] = sum0;
            }
            if (has1) {
                float sum1 = mg_warp_sum(acc1[b]);
                if (lane == 0u) {
                    y[(size_t)b * rows + row1] = sum1;
                }
            }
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
// When `d_start_pos != nullptr`, reads `*d_start_pos` for CUDA Graph replay across positions.
// Grid: (n_heads + n_kv, batch, 1), Block: (128, 1, 1). Requires `head_dim <= 128` and even.
extern "C" __global__ void mg_qk_norm_rope_kv_write(float* q, const float* k, const float* v, unsigned short* k_ring,
                                                    unsigned short* v_ring, unsigned int n_heads, unsigned int n_kv,
                                                    unsigned int head_dim, float eps, float qk_scale, float rope_theta,
                                                    unsigned int start_pos, unsigned int kv_cap,
                                                    const unsigned int* d_start_pos) {
    __shared__ float buf[128];
    __shared__ float warp_ss[4];
    __shared__ float inv_rms;
    unsigned int h_idx = blockIdx.x;
    unsigned int b = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int base_pos = d_start_pos ? *d_start_pos : start_pos;
    unsigned int pos = base_pos + b;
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

__device__ __forceinline__ unsigned char mg_act_f32_to_ue4m3(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 448.0f) return 0x7eu;
    unsigned int bits = __float_as_uint(x);
    int exp = (int)((bits >> 23) & 0xffu) - 127;
    unsigned int frac = bits & 0x7fffffu;
    if (exp < -6) {
        unsigned int q = (unsigned int)__float2uint_rn(x * 512.0f);
        return (q >= 8u) ? 0x08u : (unsigned char)q;
    }
    unsigned int e4 = (unsigned int)(exp + 7);
    unsigned int m3 = frac >> 20;
    unsigned int rem = frac & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        m3 += 1u;
        if (m3 == 8u) {
            m3 = 0u;
            e4 += 1u;
        }
    }
    if (e4 >= 15u && m3 >= 7u) return 0x7eu;
    return (unsigned char)((e4 << 3) | m3);
}

__device__ __forceinline__ unsigned char mg_act_f32_to_e2m1(float v, float* out_val) {
    unsigned int sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    unsigned int c;
    float mag;
    if (a <= 0.25f) { c = 0u; mag = 0.0f; }
    else if (a < 0.75f) { c = 1u; mag = 0.5f; }
    else if (a <= 1.25f) { c = 2u; mag = 1.0f; }
    else if (a < 1.75f) { c = 3u; mag = 1.5f; }
    else if (a <= 2.5f) { c = 4u; mag = 2.0f; }
    else if (a < 3.5f) { c = 5u; mag = 3.0f; }
    else if (a <= 5.0f) { c = 6u; mag = 4.0f; }
    else { c = 7u; mag = 6.0f; }
    *out_val = sign ? -mag : mag;
    return (unsigned char)(sign | c);
}

__device__ __forceinline__ float mg_act_quantize_block16_p0(float vals[16], float bmax, float g0,
                                                            unsigned char* out_scale, unsigned long long* out_code) {
    unsigned char sb0_byte = mg_act_f32_to_ue4m3(bmax / (6.0f * g0));
    *out_scale = sb0_byte;
    float sb0 = mg_decode_e4m3(sb0_byte) * g0;
    float inv0 = (sb0 > 0.0f) ? (1.0f / sb0) : 0.0f;
    unsigned long long packed0 = 0ull;
    float rmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q0, q1;
        unsigned int lo = mg_act_f32_to_e2m1(vals[2 * i] * inv0, &q0);
        unsigned int hi = mg_act_f32_to_e2m1(vals[2 * i + 1] * inv0, &q1);
        packed0 |= ((unsigned long long)((hi << 4) | lo)) << (8 * i);
        float r0 = vals[2 * i] - q0 * sb0;
        float r1 = vals[2 * i + 1] - q1 * sb0;
        vals[2 * i] = r0;
        vals[2 * i + 1] = r1;
        rmax = fmaxf(rmax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    *out_code = packed0;
    return rmax;
}

__device__ __forceinline__ void mg_act_quantize_block16_p1(const float vals[16], float rmax, float g1,
                                                           unsigned char* out_scale, unsigned long long* out_code) {
    unsigned char sb1_byte = mg_act_f32_to_ue4m3(rmax / (6.0f * g1));
    *out_scale = sb1_byte;
    float sb1 = mg_decode_e4m3(sb1_byte) * g1;
    float inv1 = (sb1 > 0.0f) ? (1.0f / sb1) : 0.0f;
    unsigned long long packed1 = 0ull;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q0, q1;
        unsigned int lo = mg_act_f32_to_e2m1(vals[2 * i] * inv1, &q0);
        unsigned int hi = mg_act_f32_to_e2m1(vals[2 * i + 1] * inv1, &q1);
        packed1 |= ((unsigned long long)((hi << 4) | lo)) << (8 * i);
    }
    *out_code = packed1;
}

// Coalesced single-DRAM-read dynamic-smem 3-piece residual NVFP4 activation quantizer (`cols <= 8192`,
// `cols % 64 == 0`). Stages the row in `cols * 4` bytes of shared memory (<= 32 KB -> 3 CTAs/SM) via
// coalesced `float4` reads so global DRAM bandwidth is saturated, then quantizes all 3 pieces from
// register-resident 16-element blocks.
// Grid: (n_vecs, 1, 1), Block: (512, 1, 1), Dynamic smem: `cols * 4` bytes.
extern "C" __global__ void mg_nvfp4_quantize_acts_3p(const float* x, unsigned char* codes, unsigned char* scales,
                                                     float* global_scales, unsigned int n_vecs, unsigned int cols) {
    extern __shared__ __align__(16) float4 s_x4[];
    __shared__ float smax[16];
    unsigned int v = blockIdx.x;
    if (v >= n_vecs) return;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int n_warps = blockDim.x >> 5;
    const float* xv = x + (size_t)v * cols;
    unsigned int blocks = cols >> 4;
    unsigned int n4 = cols >> 2;
    size_t piece_code_stride = (size_t)n_vecs * (cols >> 1);
    size_t piece_scale_stride = (size_t)n_vecs * blocks;

    // 1. Coalesced float4 DRAM read into smem + row max `g0`.
    float local_max = 0.0f;
    const float4* x4 = reinterpret_cast<const float4*>(xv);
    for (unsigned int i = tid; i < n4; i += blockDim.x) {
        float4 f = x4[i];
        s_x4[i] = f;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
    for (int o = 16; o > 0; o >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    if (lane == 0u) smax[warp] = local_max;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) m = fmaxf(m, smax[w]);
        float g0 = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 1.0f;
        smax[0] = g0;
        global_scales[2 * (size_t)v] = g0;
    }
    __syncthreads();
    float g0 = smax[0];

    // 2. Load each thread's 16-element block from smem into registers and quantize piece 0.
    float vals[16];
    float rmax = 0.0f;
    bool live = tid < blocks;
    if (live) {
        const float4* sb = s_x4 + 4u * tid;
        float4 f0 = sb[0], f1 = sb[1], f2 = sb[2], f3 = sb[3];
        vals[0] = f0.x; vals[1] = f0.y; vals[2] = f0.z; vals[3] = f0.w;
        vals[4] = f1.x; vals[5] = f1.y; vals[6] = f1.z; vals[7] = f1.w;
        vals[8] = f2.x; vals[9] = f2.y; vals[10] = f2.z; vals[11] = f2.w;
        vals[12] = f3.x; vals[13] = f3.y; vals[14] = f3.z; vals[15] = f3.w;
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(vals[i]));
        unsigned long long* code0 = reinterpret_cast<unsigned long long*>(codes + (size_t)v * (cols >> 1)) + tid;
        unsigned char* scale0 = scales + (size_t)v * blocks + tid;
        rmax = mg_act_quantize_block16_p0(vals, bmax, g0, scale0, code0);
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
        global_scales[2 * (size_t)v + 1] = g1;
    }
    __syncthreads();
    float g1 = smax[0];

    // 3. Quantize residual pieces 1 and 2 directly from registers.
    if (live) {
        unsigned long long* code1 =
            reinterpret_cast<unsigned long long*>(codes + piece_code_stride + (size_t)v * (cols >> 1)) + tid;
        unsigned char* scale1 = scales + piece_scale_stride + (size_t)v * blocks + tid;
        float rmax2 = mg_act_quantize_block16_p0(vals, rmax, g1, scale1, code1);
        unsigned long long* code2 =
            reinterpret_cast<unsigned long long*>(codes + 2u * piece_code_stride + (size_t)v * (cols >> 1)) + tid;
        unsigned char* scale2 = scales + 2u * piece_scale_stride + (size_t)v * blocks + tid;
        mg_act_quantize_block16_p1(vals, rmax2, g1, scale2, code2);
    }
}

// Vectorized float4 two-pass 3-piece residual NVFP4 activation quantizer for wide inputs (`cols > 8192`,
// e.g. `inter = 19968`, `fc = 33280`). Kept separate from the single-pass kernel to avoid spilling.
// Grid: (n_vecs, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void mg_nvfp4_quantize_acts_3p_wide(const float* x, unsigned char* codes, unsigned char* scales,
                                                          float* global_scales, unsigned int n_vecs,
                                                          unsigned int cols) {
    __shared__ float smax[16];
    unsigned int v = blockIdx.x;
    if (v >= n_vecs) return;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int n_warps = blockDim.x >> 5;
    const float* xv = x + (size_t)v * cols;
    unsigned int blocks = cols >> 4;
    size_t piece_code_stride = (size_t)n_vecs * (cols >> 1);
    size_t piece_scale_stride = (size_t)n_vecs * blocks;

    float local_max = 0.0f;
    const float4* x4 = reinterpret_cast<const float4*>(xv);
    unsigned int n4 = cols >> 2;
    for (unsigned int i = tid; i < n4; i += blockDim.x) {
        float4 f = x4[i];
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
    for (int o = 16; o > 0; o >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    if (lane == 0u) smax[warp] = local_max;
    __syncthreads();
    if (tid == 0u) {
        float m0 = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) m0 = fmaxf(m0, smax[w]);
        float g0 = (m0 > 0.0f) ? (m0 / (6.0f * 448.0f)) : 1.0f;
        smax[0] = g0;
        global_scales[2 * (size_t)v] = g0;
    }
    __syncthreads();
    float g0 = smax[0];

    float local_rmax = 0.0f;
    unsigned long long* code0_base = reinterpret_cast<unsigned long long*>(codes + (size_t)v * (cols >> 1));
    unsigned char* scale0_base = scales + (size_t)v * blocks;
    for (unsigned int b = tid; b < blocks; b += blockDim.x) {
        const float4* xb = reinterpret_cast<const float4*>(xv + 16u * b);
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float vals[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                          f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(vals[i]));
        float rm = mg_act_quantize_block16_p0(vals, bmax, g0, scale0_base + b, code0_base + b);
        local_rmax = fmaxf(local_rmax, rm);
    }
    for (int o = 16; o > 0; o >>= 1) local_rmax = fmaxf(local_rmax, __shfl_xor_sync(0xffffffffu, local_rmax, o));
    if (lane == 0u) smax[warp] = local_rmax;
    __syncthreads();
    if (tid == 0u) {
        float m1 = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) m1 = fmaxf(m1, smax[w]);
        float g1 = (m1 > 0.0f) ? (m1 / (6.0f * 448.0f)) : 1.0f;
        smax[0] = g1;
        global_scales[2 * (size_t)v + 1] = g1;
    }
    __syncthreads();
    float g1 = smax[0];

    unsigned long long* code1_base =
        reinterpret_cast<unsigned long long*>(codes + piece_code_stride + (size_t)v * (cols >> 1));
    unsigned char* scale1_base = scales + piece_scale_stride + (size_t)v * blocks;
    unsigned long long* code2_base =
        reinterpret_cast<unsigned long long*>(codes + 2u * piece_code_stride + (size_t)v * (cols >> 1));
    unsigned char* scale2_base = scales + 2u * piece_scale_stride + (size_t)v * blocks;
    for (unsigned int b = tid; b < blocks; b += blockDim.x) {
        const float4* xb = reinterpret_cast<const float4*>(xv + 16u * b);
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float vals[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                          f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float sb0 = mg_decode_e4m3(scale0_base[b]) * g0;
        unsigned long long c0 = code0_base[b];
        float2 p0, p1, p2, p3, p4, p5, p6, p7;
        mg_decode_e2m1x8((unsigned int)(c0 & 0xffffffffull), p0, p1, p2, p3);
        mg_decode_e2m1x8((unsigned int)(c0 >> 32), p4, p5, p6, p7);
        vals[0] -= p0.x * sb0; vals[1] -= p0.y * sb0; vals[2] -= p1.x * sb0; vals[3] -= p1.y * sb0;
        vals[4] -= p2.x * sb0; vals[5] -= p2.y * sb0; vals[6] -= p3.x * sb0; vals[7] -= p3.y * sb0;
        vals[8] -= p4.x * sb0; vals[9] -= p4.y * sb0; vals[10] -= p5.x * sb0; vals[11] -= p5.y * sb0;
        vals[12] -= p6.x * sb0; vals[13] -= p6.y * sb0; vals[14] -= p7.x * sb0; vals[15] -= p7.y * sb0;
        float rmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) rmax = fmaxf(rmax, fabsf(vals[i]));
        float rmax2 = mg_act_quantize_block16_p0(vals, rmax, g1, scale1_base + b, code1_base + b);
        mg_act_quantize_block16_p1(vals, rmax2, g1, scale2_base + b, code2_base + b);
    }
}

// Single-DRAM-read dynamic-shared-memory 3-piece NVFP4 activation quantizer (`8192 < cols <= 24576`,
// `cols % 64 == 0`). Caches the row (up to `24,576 * 4 = 98,304 B <= 99 KB` opt-in smem on sm_121a)
// once from DRAM, writes piece-0 residuals back into smem, and quantizes pieces 1 and 2 from smem
// without re-reading DRAM or re-decoding piece 0. Bit-identical to `mg_nvfp4_quantize_acts_3p_wide`.
// Grid: (n_vecs, 1, 1), Block: (512, 1, 1), Dynamic smem: `cols * 4` bytes.
extern "C" __global__ void mg_nvfp4_quantize_acts_3p_smem(const float* x, unsigned char* codes, unsigned char* scales,
                                                          float* global_scales, unsigned int n_vecs,
                                                          unsigned int cols) {
    extern __shared__ __align__(16) float s_x[];
    __shared__ float smax[16];
    unsigned int v = blockIdx.x;
    if (v >= n_vecs) return;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int n_warps = blockDim.x >> 5;
    const float* xv = x + (size_t)v * cols;
    unsigned int blocks = cols >> 4;
    size_t piece_code_stride = (size_t)n_vecs * (cols >> 1);
    size_t piece_scale_stride = (size_t)n_vecs * blocks;

    // 1. Single coalesced global float4 read into smem + row max `g0`.
    float local_max = 0.0f;
    const float4* x4 = reinterpret_cast<const float4*>(xv);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    unsigned int n4 = cols >> 2;
    for (unsigned int i = tid; i < n4; i += blockDim.x) {
        float4 f = x4[i];
        sx4[i] = f;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
    for (int o = 16; o > 0; o >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    if (lane == 0u) smax[warp] = local_max;
    __syncthreads();
    if (tid == 0u) {
        float m0 = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) m0 = fmaxf(m0, smax[w]);
        float g0 = (m0 > 0.0f) ? (m0 / (6.0f * 448.0f)) : 1.0f;
        smax[0] = g0;
        global_scales[2 * (size_t)v] = g0;
    }
    __syncthreads();
    float g0 = smax[0];

    // 2. Quantize piece 0 from smem, overwrite smem with residual, and compute residual max `g1`.
    float local_rmax = 0.0f;
    unsigned long long* code0_base = reinterpret_cast<unsigned long long*>(codes + (size_t)v * (cols >> 1));
    unsigned char* scale0_base = scales + (size_t)v * blocks;
    for (unsigned int b = tid; b < blocks; b += blockDim.x) {
        float4* sb = sx4 + 4u * b;
        float4 f0 = sb[0], f1 = sb[1], f2 = sb[2], f3 = sb[3];
        float vals[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                          f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(vals[i]));
        float rm = mg_act_quantize_block16_p0(vals, bmax, g0, scale0_base + b, code0_base + b);
        sb[0] = make_float4(vals[0], vals[1], vals[2], vals[3]);
        sb[1] = make_float4(vals[4], vals[5], vals[6], vals[7]);
        sb[2] = make_float4(vals[8], vals[9], vals[10], vals[11]);
        sb[3] = make_float4(vals[12], vals[13], vals[14], vals[15]);
        local_rmax = fmaxf(local_rmax, rm);
    }
    for (int o = 16; o > 0; o >>= 1) local_rmax = fmaxf(local_rmax, __shfl_xor_sync(0xffffffffu, local_rmax, o));
    if (lane == 0u) smax[warp] = local_rmax;
    __syncthreads();
    if (tid == 0u) {
        float m1 = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) m1 = fmaxf(m1, smax[w]);
        float g1 = (m1 > 0.0f) ? (m1 / (6.0f * 448.0f)) : 1.0f;
        smax[0] = g1;
        global_scales[2 * (size_t)v + 1] = g1;
    }
    __syncthreads();
    float g1 = smax[0];

    // 3. Quantize pieces 1 and 2 directly from cached residuals in smem.
    unsigned long long* code1_base =
        reinterpret_cast<unsigned long long*>(codes + piece_code_stride + (size_t)v * (cols >> 1));
    unsigned char* scale1_base = scales + piece_scale_stride + (size_t)v * blocks;
    unsigned long long* code2_base =
        reinterpret_cast<unsigned long long*>(codes + 2u * piece_code_stride + (size_t)v * (cols >> 1));
    unsigned char* scale2_base = scales + 2u * piece_scale_stride + (size_t)v * blocks;
    for (unsigned int b = tid; b < blocks; b += blockDim.x) {
        const float4* sb = sx4 + 4u * b;
        float4 f0 = sb[0], f1 = sb[1], f2 = sb[2], f3 = sb[3];
        float vals[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                          f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float rmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) rmax = fmaxf(rmax, fabsf(vals[i]));
        float rmax2 = mg_act_quantize_block16_p0(vals, rmax, g1, scale1_base + b, code1_base + b);
        mg_act_quantize_block16_p1(vals, rmax2, g1, scale2_base + b, code2_base + b);
    }
}

// Coalesced fused post-sublayer centered RMSNorm + residual update + pre-sublayer RMSNorm + 3-piece
// residual NVFP4 activation quantization (`hidden <= 8192`, `hidden % 64 == 0`).
// Stages intermediate vectors in `hidden * 4` bytes of dynamic smem (<= 32 KB -> 3 CTAs/SM) so all
// global reads/writes of `d`, `x`, `post_w`, and `pre_w` are 100% coalesced `float4`/`uint2` bursts,
// then quantizes all 3 pieces from register-resident 16-element blocks.
// Grid: (batch, 1, 1), Block: (512, 1, 1), Dynamic smem: `hidden * 4` bytes.
extern "C" __global__ void mg_post_norm_res_pre_norm_q3p(float* __restrict__ x_all, const float* __restrict__ d_all,
                                                         const unsigned short* __restrict__ post_w,
                                                         const unsigned short* __restrict__ pre_w,
                                                         unsigned char* __restrict__ codes,
                                                         unsigned char* __restrict__ scales,
                                                         float* __restrict__ global_scales, unsigned int hidden,
                                                         float post_eps, float pre_eps, unsigned int pre_centered,
                                                         unsigned int batch) {
    extern __shared__ __align__(16) float4 s4[];
    __shared__ float smem_red[16];
    unsigned int v = blockIdx.x;
    if (v >= batch) return;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int n_warps = blockDim.x >> 5;
    unsigned int blocks = hidden >> 4;
    unsigned int n4 = hidden >> 2;

    float4* x4 = reinterpret_cast<float4*>(x_all + (size_t)v * hidden);
    const float4* d4 = reinterpret_cast<const float4*>(d_all + (size_t)v * hidden);
    const uint2* post_w4 = reinterpret_cast<const uint2*>(post_w);
    const uint2* pre_w4 = reinterpret_cast<const uint2*>(pre_w);

    // 1. Coalesced float4 load of delta into smem + post-norm inverse RMS.
    float ss1 = 0.0f;
    for (unsigned int i = tid; i < n4; i += blockDim.x) {
        float4 dv = d4[i];
        s4[i] = dv;
        ss1 += dv.x * dv.x + dv.y * dv.y + dv.z * dv.z + dv.w * dv.w;
    }
    ss1 = mg_warp_sum(ss1);
    if (lane == 0u) smem_red[warp] = ss1;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) total += smem_red[w];
        smem_red[0] = rsqrtf(total / (float)hidden + post_eps);
    }
    __syncthreads();
    float s_post = smem_red[0];

    // 2. Coalesced update `x += d * s_post * (1 + post_w)` in place + pre-norm inverse RMS.
    float ss2 = 0.0f;
    for (unsigned int i = tid; i < n4; i += blockDim.x) {
        float4 dv = s4[i];
        float4 xv = x4[i];
        uint2 pw = post_w4[i];
        float p0 = 1.0f + mg_bf16_to_f32((unsigned short)(pw.x & 0xffffu));
        float p1 = 1.0f + mg_bf16_to_f32((unsigned short)(pw.x >> 16));
        float p2 = 1.0f + mg_bf16_to_f32((unsigned short)(pw.y & 0xffffu));
        float p3 = 1.0f + mg_bf16_to_f32((unsigned short)(pw.y >> 16));
        float4 uv = make_float4(xv.x + dv.x * s_post * p0, xv.y + dv.y * s_post * p1,
                                xv.z + dv.z * s_post * p2, xv.w + dv.w * s_post * p3);
        x4[i] = uv;
        s4[i] = uv;
        ss2 += uv.x * uv.x + uv.y * uv.y + uv.z * uv.z + uv.w * uv.w;
    }
    ss2 = mg_warp_sum(ss2);
    if (lane == 0u) smem_red[warp] = ss2;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) total += smem_red[w];
        smem_red[0] = rsqrtf(total / (float)hidden + pre_eps);
    }
    __syncthreads();
    float s_pre = smem_red[0];

    // 3. Coalesced pre-norm into smem + row max `g0`.
    float bias = pre_centered ? 1.0f : 0.0f;
    float local_max = 0.0f;
    for (unsigned int i = tid; i < n4; i += blockDim.x) {
        float4 uv = s4[i];
        uint2 nw = pre_w4[i];
        float w0 = bias + mg_bf16_to_f32((unsigned short)(nw.x & 0xffffu));
        float w1 = bias + mg_bf16_to_f32((unsigned short)(nw.x >> 16));
        float w2 = bias + mg_bf16_to_f32((unsigned short)(nw.y & 0xffffu));
        float w3 = bias + mg_bf16_to_f32((unsigned short)(nw.y >> 16));
        float4 yv = make_float4(uv.x * s_pre * w0, uv.y * s_pre * w1, uv.z * s_pre * w2, uv.w * s_pre * w3);
        s4[i] = yv;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w))));
    }
    for (int o = 16; o > 0; o >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, o));
    if (lane == 0u) smem_red[warp] = local_max;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) m = fmaxf(m, smem_red[w]);
        float g0 = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 1.0f;
        smem_red[0] = g0;
        global_scales[2 * (size_t)v] = g0;
    }
    __syncthreads();
    float g0 = smem_red[0];

    // 4. Quantize piece 0 from smem into registers -> compute `g1` -> quantize residual pieces 1 and 2.
    size_t piece_code_stride = (size_t)batch * (hidden >> 1);
    size_t piece_scale_stride = (size_t)batch * blocks;
    float vals[16];
    float rmax = 0.0f;
    bool live = tid < blocks;
    if (live) {
        const float4* sb = s4 + 4u * tid;
        float4 f0 = sb[0], f1 = sb[1], f2 = sb[2], f3 = sb[3];
        vals[0] = f0.x; vals[1] = f0.y; vals[2] = f0.z; vals[3] = f0.w;
        vals[4] = f1.x; vals[5] = f1.y; vals[6] = f1.z; vals[7] = f1.w;
        vals[8] = f2.x; vals[9] = f2.y; vals[10] = f2.z; vals[11] = f2.w;
        vals[12] = f3.x; vals[13] = f3.y; vals[14] = f3.z; vals[15] = f3.w;
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(vals[i]));
        unsigned long long* code0 = reinterpret_cast<unsigned long long*>(codes + (size_t)v * (hidden >> 1)) + tid;
        unsigned char* scale0 = scales + (size_t)v * blocks + tid;
        rmax = mg_act_quantize_block16_p0(vals, bmax, g0, scale0, code0);
    }
    float wrmax = rmax;
    for (int o = 16; o > 0; o >>= 1) wrmax = fmaxf(wrmax, __shfl_xor_sync(0xffffffffu, wrmax, o));
    if (lane == 0u) smem_red[warp] = wrmax;
    __syncthreads();
    if (tid == 0u) {
        float m1 = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) m1 = fmaxf(m1, smem_red[w]);
        float g1 = (m1 > 0.0f) ? (m1 / (6.0f * 448.0f)) : 1.0f;
        smem_red[0] = g1;
        global_scales[2 * (size_t)v + 1] = g1;
    }
    __syncthreads();
    float g1 = smem_red[0];

    if (live) {
        unsigned long long* code1 =
            reinterpret_cast<unsigned long long*>(codes + piece_code_stride + (size_t)v * (hidden >> 1)) + tid;
        unsigned char* scale1 = scales + piece_scale_stride + (size_t)v * blocks + tid;
        float rmax2 = mg_act_quantize_block16_p0(vals, rmax, g1, scale1, code1);
        unsigned long long* code2 =
            reinterpret_cast<unsigned long long*>(codes + 2u * piece_code_stride + (size_t)v * (hidden >> 1)) + tid;
        unsigned char* scale2 = scales + 2u * piece_scale_stride + (size_t)v * blocks + tid;
        mg_act_quantize_block16_p1(vals, rmax2, g1, scale2, code2);
    }
}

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

__device__ __forceinline__ void mg_cp_async_8(void* dst_smem, const void* src_gmem, bool pred) {
    unsigned int dst = static_cast<unsigned int>(__cvta_generic_to_shared(dst_smem));
    unsigned int src_size = pred ? 8u : 0u;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src_gmem), "r"(src_size)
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
// Grid: (ceil(batch / 64), rows / 64, 1), Block: (128, 1, 1).
// Swizzled so all N-tiles of the same M-tile run concurrently and share weights in L2.
extern "C" __global__ void mg_nvfp4_mma_gemm(const unsigned char* w_codes, const unsigned char* w_scales, float scale2,
                                             const unsigned char* act_codes, const unsigned char* act_scales,
                                             const float* act_gscales, float* y, unsigned int rows, unsigned int cols,
                                             unsigned int batch) {
    unsigned int m_tile = blockIdx.y;
    unsigned int n_base = blockIdx.x * 64u;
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

// 64-byte-burst (K_TILE = 128) L2-swizzled 2-stage cp.async native sm_121a NVFP4 MMA dense GEMM
// for prefill (`batch > 16`, `rows % 64 == 0`, `cols % 128 == 0`).
// 4 consecutive threads load 64 contiguous bytes/row (doubling burst width vs K_TILE = 64) and
// total static smem is 44.5 KB (< 48 KB).
// Grid: (ceil(batch / 64), rows / 64, 1), Block: (128, 1, 1).
struct MgNvfp4GemmK128Stage {
    unsigned int a_codes[64][20];
    unsigned int a_scales[64][2];
    unsigned int b_codes[MG_NVFP4_ACT_PIECES][64][20];
    unsigned int b_scales[MG_NVFP4_ACT_PIECES][64][2];
};
union MgNvfp4GemmK128Smem {
    MgNvfp4GemmK128Stage st[2];
    float epi[64][68];
};

extern "C" __global__ void mg_nvfp4_mma_gemm_k128(const unsigned char* w_codes, const unsigned char* w_scales,
                                                  float scale2, const unsigned char* act_codes,
                                                  const unsigned char* act_scales, const float* act_gscales, float* y,
                                                  unsigned int rows, unsigned int cols, unsigned int batch) {
    unsigned int m_tile = blockIdx.y;
    unsigned int n_base = blockIdx.x * 64u;
    if (n_base >= batch) return;
    unsigned int count = batch - n_base;
    if (count > 64u) count = 64u;
    unsigned int n_tiles = (count + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    __shared__ alignas(16) MgNvfp4GemmK128Smem smem;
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

    // 128 threads = 32 rows x 4 contiguous 16B chunks (64 contiguous bytes/row); 2 passes cover 64 rows.
    unsigned int ar0 = tid >> 2; // 0..31
    unsigned int aq = tid & 3u;  // 0..3
    const unsigned char* a_ptr0 = wc_base + (size_t)ar0 * code_row_stride + aq * 16u;
    const unsigned char* a_ptr1 = wc_base + (size_t)(ar0 + 32u) * code_row_stride + aq * 16u;

    bool b0_active = ar0 < active_n;
    bool b0_live = ar0 < count;
    bool b1_active = (ar0 + 32u) < active_n;
    bool b1_live = (ar0 + 32u) < count;
    const unsigned char* b0_ptr0 =
        act_codes + (size_t)(n_base + (b0_live ? ar0 : 0u)) * code_row_stride + aq * 16u;
    const unsigned char* b0_ptr1 =
        act_codes + (size_t)(n_base + (b1_live ? (ar0 + 32u) : 0u)) * code_row_stride + aq * 16u;

    unsigned int sc_half = tid >> 6; // 0 or 1
    unsigned int sc_idx = tid & 63u; // 0..63
    bool sc_b_active = sc_idx < active_n;
    bool sc_b_live = sc_idx < count;
    unsigned int sc_tok = n_base + (sc_b_live ? sc_idx : 0u);
    const unsigned char* as_ptr = (sc_half == 0u) ? (ws_base + (size_t)sc_idx * scale_row_stride) : nullptr;
    const unsigned char* bs_ptr = act_scales + (size_t)sc_half * piece_scale_stride + (size_t)sc_tok * scale_row_stride;
    const unsigned char* bs2_ptr =
        (sc_half == 0u) ? (act_scales + 2u * piece_scale_stride + (size_t)sc_tok * scale_row_stride) : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 64u;
        size_t soff = (size_t)kt * 8u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[ar0][aq * 4u], a_ptr0 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[ar0 + 32u][aq * 4u], a_ptr1 + coff, true);
        if (b0_active) {
            mg_cp_async_16(&smem.st[st_idx].b_codes[0][ar0][aq * 4u], b0_ptr0 + coff, b0_live);
            mg_cp_async_16(&smem.st[st_idx].b_codes[1][ar0][aq * 4u], b0_ptr0 + piece_code_stride + coff, b0_live);
            mg_cp_async_16(&smem.st[st_idx].b_codes[2][ar0][aq * 4u], b0_ptr0 + 2u * piece_code_stride + coff, b0_live);
        }
        if (b1_active) {
            mg_cp_async_16(&smem.st[st_idx].b_codes[0][ar0 + 32u][aq * 4u], b0_ptr1 + coff, b1_live);
            mg_cp_async_16(&smem.st[st_idx].b_codes[1][ar0 + 32u][aq * 4u], b0_ptr1 + piece_code_stride + coff,
                           b1_live);
            mg_cp_async_16(&smem.st[st_idx].b_codes[2][ar0 + 32u][aq * 4u], b0_ptr1 + 2u * piece_code_stride + coff,
                           b1_live);
        }
        if (sc_half == 0u) {
            mg_cp_async_8(&smem.st[st_idx].a_scales[sc_idx][0], as_ptr + soff, true);
            if (sc_b_active) {
                mg_cp_async_8(&smem.st[st_idx].b_scales[2][sc_idx][0], bs2_ptr + soff, sc_b_live);
            }
        }
        if (sc_b_active) {
            mg_cp_async_8(&smem.st[st_idx].b_scales[sc_half][sc_idx][0], bs_ptr + soff, sc_b_live);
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

    unsigned int k_tiles = cols >> 7; // cols / 128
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
        for (unsigned int sub = 0u; sub < 2u; ++sub) {
            unsigned int sc = sub * 8u;
            unsigned int a0 = smem.st[cur].a_codes[r0_smem][sc + t];
            unsigned int a1 = smem.st[cur].a_codes[r1_smem][sc + t];
            unsigned int a2 = smem.st[cur].a_codes[r0_smem][sc + 4u + t];
            unsigned int a3 = smem.st[cur].a_codes[r1_smem][sc + 4u + t];
            unsigned int sa = (t == 0u) ? smem.st[cur].a_scales[r0_smem][sub]
                            : ((t == 1u) ? smem.st[cur].a_scales[r1_smem][sub] : 0u);

#pragma unroll
            for (unsigned int nt = 0u; nt < 8u; ++nt) {
                if (nt < n_tiles) {
                    unsigned int bn = nt * 8u + g;
                    unsigned int b0 = smem.st[cur].b_codes[0][bn][sc + t];
                    unsigned int b1 = smem.st[cur].b_codes[0][bn][sc + 4u + t];
                    unsigned int sb = (t == 0u) ? smem.st[cur].b_scales[0][bn][sub] : 0u;
                    mg_mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1,
                                          sa, sb);

                    unsigned int b0_1 = smem.st[cur].b_codes[1][bn][sc + t];
                    unsigned int b1_1 = smem.st[cur].b_codes[1][bn][sc + 4u + t];
                    unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn][sub] : 0u;
                    mg_mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_1,
                                          b1_1, sa, sb_1);

                    unsigned int b0_2 = smem.st[cur].b_codes[2][bn][sc + t];
                    unsigned int b1_2 = smem.st[cur].b_codes[2][bn][sc + 4u + t];
                    unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn][sub] : 0u;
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

    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    for (unsigned int ln = tid >> 4; ln < count; ln += 8u) {
        float4 out_v = *reinterpret_cast<const float4*>(&smem.epi[ln][r_vec]);
        *reinterpret_cast<float4*>(y + (size_t)(n_base + ln) * rows + row_base) = out_v;
    }
}

// High-reuse 64-byte-burst (M = 128, N = 32, K = 128) L2-swizzled 2-stage cp.async native sm_121a
// NVFP4 MMA dense GEMM for prefill (`batch > 16`, `rows % 128 == 0`, `cols % 128 == 0`).
// Each of 4 warps computes 32 output rows (2 M-tiles) x up to 32 tokens, reusing every activation
// B fragment from smem across 2 M-tiles (2x fewer LDS instructions -> ~155+ TFLOPS on GB10).
// Static smem is 39.4 KB (< 48 KB).
// Grid: (ceil(batch / 32), rows / 128, 1), Block: (128, 1, 1).
template <int PIECES>
struct MgNvfp4GemmM128K128Stage {
    unsigned int a_codes[2][64][20];
    unsigned int a_scales[2][64][2];
    unsigned int b_codes[PIECES][32][20];
    unsigned int b_scales[PIECES][32][2];
};
template <int PIECES>
union MgNvfp4GemmM128K128Smem {
    MgNvfp4GemmM128K128Stage<PIECES> st[2];
    float epi[32][132];
};

template <int PIECES>
__device__ __forceinline__ void mg_nvfp4_mma_gemm_m128_k128_impl(
    const unsigned char* w_codes, const unsigned char* w_scales, float scale2, const unsigned char* act_codes,
    const unsigned char* act_scales, const float* act_gscales, float* dst, unsigned int dst_row0,
    unsigned int dst_stride, unsigned int m_tile, unsigned int cols, unsigned int batch) {
    unsigned int n_base = blockIdx.x * 32u;
    if (n_base >= batch) return;
    unsigned int count = batch - n_base;
    if (count > 32u) count = 32u;
    unsigned int n_tiles = (count + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    __shared__ alignas(16) MgNvfp4GemmM128K128Smem<PIECES> smem;
    __shared__ float s_g0[32];
    __shared__ float s_g1[32];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 32u) {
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

    const unsigned char* wc_lo = w_codes + (size_t)(m_tile * 128u) * code_row_stride;
    const unsigned char* ws_lo = w_scales + (size_t)(m_tile * 128u) * scale_row_stride;
    const unsigned char* wc_hi = wc_lo + (size_t)64u * code_row_stride;
    const unsigned char* ws_hi = ws_lo + (size_t)64u * scale_row_stride;

    unsigned int ar0 = tid >> 2;
    unsigned int aq = tid & 3u;
    const unsigned char* a0_ptr0 = wc_lo + (size_t)ar0 * code_row_stride + aq * 16u;
    const unsigned char* a0_ptr1 = wc_lo + (size_t)(ar0 + 32u) * code_row_stride + aq * 16u;
    const unsigned char* a1_ptr0 = wc_hi + (size_t)ar0 * code_row_stride + aq * 16u;
    const unsigned char* a1_ptr1 = wc_hi + (size_t)(ar0 + 32u) * code_row_stride + aq * 16u;

    bool b_active = ar0 < active_n;
    bool b_live = ar0 < count;
    const unsigned char* b0_ptr = act_codes + (size_t)(n_base + (b_live ? ar0 : 0u)) * code_row_stride + aq * 16u;

    unsigned int as_h = tid >> 6;
    unsigned int as_r = tid & 63u;
    const unsigned char* as_ptr = ((as_h == 0u) ? ws_lo : ws_hi) + (size_t)as_r * scale_row_stride;

    unsigned int bs_p = tid >> 5;
    unsigned int bs_n = tid & 31u;
    bool bs_active = (tid < (unsigned int)(PIECES * 32)) && (bs_n < active_n);
    bool bs_live = bs_n < count;
    const unsigned char* bs_ptr =
        bs_active
            ? (act_scales + (size_t)bs_p * piece_scale_stride + (size_t)(n_base + (bs_live ? bs_n : 0u)) * scale_row_stride)
            : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 64u;
        size_t soff = (size_t)kt * 8u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[0][ar0][aq * 4u], a0_ptr0 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[0][ar0 + 32u][aq * 4u], a0_ptr1 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[1][ar0][aq * 4u], a1_ptr0 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[1][ar0 + 32u][aq * 4u], a1_ptr1 + coff, true);
        if (b_active) {
            mg_cp_async_16(&smem.st[st_idx].b_codes[0][ar0][aq * 4u], b0_ptr + coff, b_live);
            mg_cp_async_16(&smem.st[st_idx].b_codes[1][ar0][aq * 4u], b0_ptr + piece_code_stride + coff, b_live);
            if constexpr (PIECES == 3) {
                mg_cp_async_16(&smem.st[st_idx].b_codes[2][ar0][aq * 4u], b0_ptr + 2u * piece_code_stride + coff,
                               b_live);
            }
        }
        mg_cp_async_8(&smem.st[st_idx].a_scales[as_h][as_r][0], as_ptr + soff, true);
        if (bs_active) {
            mg_cp_async_8(&smem.st[st_idx].b_scales[bs_p][bs_n][0], bs_ptr + soff, bs_live);
        }
        mg_cp_async_commit();
    };

    float d0_hi[4][4], d0_lo[4][4], d1_hi[4][4], d1_lo[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        d0_hi[nt][0] = 0.0f; d0_hi[nt][1] = 0.0f; d0_hi[nt][2] = 0.0f; d0_hi[nt][3] = 0.0f;
        d0_lo[nt][0] = 0.0f; d0_lo[nt][1] = 0.0f; d0_lo[nt][2] = 0.0f; d0_lo[nt][3] = 0.0f;
        d1_hi[nt][0] = 0.0f; d1_hi[nt][1] = 0.0f; d1_hi[nt][2] = 0.0f; d1_hi[nt][3] = 0.0f;
        d1_lo[nt][0] = 0.0f; d1_lo[nt][1] = 0.0f; d1_lo[nt][2] = 0.0f; d1_lo[nt][3] = 0.0f;
    }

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
        for (unsigned int sub = 0u; sub < 2u; ++sub) {
            unsigned int sc = sub * 8u;
            unsigned int a00 = smem.st[cur].a_codes[0][r0_smem][sc + t];
            unsigned int a01 = smem.st[cur].a_codes[0][r1_smem][sc + t];
            unsigned int a02 = smem.st[cur].a_codes[0][r0_smem][sc + 4u + t];
            unsigned int a03 = smem.st[cur].a_codes[0][r1_smem][sc + 4u + t];
            unsigned int sa0 = (t == 0u) ? smem.st[cur].a_scales[0][r0_smem][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[0][r1_smem][sub] : 0u);

            unsigned int a10 = smem.st[cur].a_codes[1][r0_smem][sc + t];
            unsigned int a11 = smem.st[cur].a_codes[1][r1_smem][sc + t];
            unsigned int a12 = smem.st[cur].a_codes[1][r0_smem][sc + 4u + t];
            unsigned int a13 = smem.st[cur].a_codes[1][r1_smem][sc + 4u + t];
            unsigned int sa1 = (t == 0u) ? smem.st[cur].a_scales[1][r0_smem][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[1][r1_smem][sub] : 0u);

#pragma unroll
            for (unsigned int nt = 0u; nt < 4u; ++nt) {
                if (nt < n_tiles) {
                    unsigned int bn = nt * 8u + g;
                    unsigned int b0 = smem.st[cur].b_codes[0][bn][sc + t];
                    unsigned int b1 = smem.st[cur].b_codes[0][bn][sc + 4u + t];
                    unsigned int sb = (t == 0u) ? smem.st[cur].b_scales[0][bn][sub] : 0u;
                    mg_mma_nvfp4_m16n8k64(d0_hi[nt][0], d0_hi[nt][1], d0_hi[nt][2], d0_hi[nt][3], a00, a01, a02, a03,
                                          b0, b1, sa0, sb);
                    mg_mma_nvfp4_m16n8k64(d1_hi[nt][0], d1_hi[nt][1], d1_hi[nt][2], d1_hi[nt][3], a10, a11, a12, a13,
                                          b0, b1, sa1, sb);

                    unsigned int b0_1 = smem.st[cur].b_codes[1][bn][sc + t];
                    unsigned int b1_1 = smem.st[cur].b_codes[1][bn][sc + 4u + t];
                    unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn][sub] : 0u;
                    mg_mma_nvfp4_m16n8k64(d0_lo[nt][0], d0_lo[nt][1], d0_lo[nt][2], d0_lo[nt][3], a00, a01, a02, a03,
                                          b0_1, b1_1, sa0, sb_1);
                    mg_mma_nvfp4_m16n8k64(d1_lo[nt][0], d1_lo[nt][1], d1_lo[nt][2], d1_lo[nt][3], a10, a11, a12, a13,
                                          b0_1, b1_1, sa1, sb_1);

                    if constexpr (PIECES == 3) {
                        unsigned int b0_2 = smem.st[cur].b_codes[2][bn][sc + t];
                        unsigned int b1_2 = smem.st[cur].b_codes[2][bn][sc + 4u + t];
                        unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn][sub] : 0u;
                        mg_mma_nvfp4_m16n8k64(d0_lo[nt][0], d0_lo[nt][1], d0_lo[nt][2], d0_lo[nt][3], a00, a01, a02,
                                              a03, b0_2, b1_2, sa0, sb_2);
                        mg_mma_nvfp4_m16n8k64(d1_lo[nt][0], d1_lo[nt][1], d1_lo[nt][2], d1_lo[nt][3], a10, a11, a12,
                                              a13, b0_2, b1_2, sa1, sb_2);
                    }
                }
            }
        }
        __syncthreads();
    }

    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
#pragma unroll
    for (unsigned int nt = 0u; nt < 4u; ++nt) {
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < count) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                smem.epi[col0][r0_smem] = (d0_hi[nt][0] * g0 + d0_lo[nt][0] * g1) * scale2;
                smem.epi[col0][r1_smem] = (d0_hi[nt][2] * g0 + d0_lo[nt][2] * g1) * scale2;
                smem.epi[col0][64u + r0_smem] = (d1_hi[nt][0] * g0 + d1_lo[nt][0] * g1) * scale2;
                smem.epi[col0][64u + r1_smem] = (d1_hi[nt][2] * g0 + d1_lo[nt][2] * g1) * scale2;
            }
            if (col1 < count) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.epi[col1][r0_smem] = (d0_hi[nt][1] * g0 + d0_lo[nt][1] * g1) * scale2;
                smem.epi[col1][r1_smem] = (d0_hi[nt][3] * g0 + d0_lo[nt][3] * g1) * scale2;
                smem.epi[col1][64u + r0_smem] = (d1_hi[nt][1] * g0 + d1_lo[nt][1] * g1) * scale2;
                smem.epi[col1][64u + r1_smem] = (d1_hi[nt][3] * g0 + d1_lo[nt][3] * g1) * scale2;
            }
        }
    }
    __syncthreads();

    // Coalesced float4 output store: 128 threads = 4 rows x 32 float4s (128 floats per row).
    unsigned int r_vec = (tid & 31u) * 4u;
    unsigned int row_base = dst_row0 + r_vec;
    for (unsigned int ln = tid >> 5; ln < count; ln += 4u) {
        float4 out_v = *reinterpret_cast<const float4*>(&smem.epi[ln][r_vec]);
        *reinterpret_cast<float4*>(dst + (size_t)(n_base + ln) * dst_stride + row_base) = out_v;
    }
}

extern "C" __global__ void mg_nvfp4_mma_gemm_m128_k128(const unsigned char* w_codes, const unsigned char* w_scales,
                                                       float scale2, const unsigned char* act_codes,
                                                       const unsigned char* act_scales, const float* act_gscales,
                                                       float* y, unsigned int rows, unsigned int cols,
                                                       unsigned int batch) {
    unsigned int m_tile = blockIdx.y;
    mg_nvfp4_mma_gemm_m128_k128_impl<3>(w_codes, w_scales, scale2, act_codes, act_scales, act_gscales, y, m_tile * 128u,
                                        rows, m_tile, cols, batch);
}

// Fused prefill Q + K + V + attn_gate MMA GEMM over concatenated `[q, k, v, gate]` weights.
// Requires `q_dim % 128 == 0`, `kv_dim % 128 == 0`, `cols % 128 == 0` so every 128-row CTA
// sits inside a single segment and uses that segment's `weight_scale_2` and destination buffer.
// Grid: (ceil(batch / 32), (2 * q_dim + 2 * kv_dim) / 128, 1), Block: (128, 1, 1).
extern "C" __global__ void mg_nvfp4_mma_gemm_m128_k128_qkvg(
    const unsigned char* w_codes, const unsigned char* w_scales, float q_scale2, float k_scale2, float v_scale2,
    float g_scale2, const unsigned char* act_codes, const unsigned char* act_scales, const float* act_gscales,
    float* y_q, float* y_k, float* y_v, float* y_g, unsigned int q_dim, unsigned int kv_dim, unsigned int cols,
    unsigned int batch) {
    unsigned int m_tile = blockIdx.y;
    unsigned int global_row0 = m_tile * 128u;
    float* dst;
    unsigned int dst_row0;
    unsigned int dst_stride;
    float scale2;
    if (global_row0 < q_dim) {
        dst = y_q;
        dst_row0 = global_row0;
        dst_stride = q_dim;
        scale2 = q_scale2;
    } else if (global_row0 < q_dim + kv_dim) {
        dst = y_k;
        dst_row0 = global_row0 - q_dim;
        dst_stride = kv_dim;
        scale2 = k_scale2;
    } else if (global_row0 < q_dim + 2u * kv_dim) {
        dst = y_v;
        dst_row0 = global_row0 - (q_dim + kv_dim);
        dst_stride = kv_dim;
        scale2 = v_scale2;
    } else {
        dst = y_g;
        dst_row0 = global_row0 - (q_dim + 2u * kv_dim);
        dst_stride = q_dim;
        scale2 = g_scale2;
    }
    mg_nvfp4_mma_gemm_m128_k128_impl<3>(w_codes, w_scales, scale2, act_codes, act_scales, act_gscales, dst, dst_row0,
                                        dst_stride, m_tile, cols, batch);
}

// 256-thread 2-stage XOR-swizzled dynamic-smem (46,080 B -> 2 CTAs/SM = 16 warps/SM on GB10)
// M = 128, N = 64, K = 128 native sm_121a NVFP4 MMA dense GEMM with `ldmatrix.m8n8.x4` for
// prefill (`batch > 32`, `rows % 128 == 0`, `cols % 128 == 0`).
// Zero-padding XOR swizzle (`q_swz = q ^ ((row >> 1) & 3)`) guarantees conflict-free 16B
// `cp.async` stores and `ldmatrix.m8n8.x4` loads while halving smem so 2 CTAs/SM fit in 99 KB.
// Grid: (ceil(batch / 64), rows / 128, 1), Block: (256, 1, 1), Dynamic smem: 46,080 B.
__device__ __forceinline__ void mg_ldmatrix_x4(unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
                                               const void* smem_ptr) {
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

struct MgNvfp4GemmM128N64K128Stage {
    unsigned int a_codes[2][64][16];
    unsigned int a_scales[2][64][2];
    unsigned int b_codes[MG_NVFP4_ACT_PIECES][64][16];
    unsigned int b_scales[MG_NVFP4_ACT_PIECES][64][2];
};
union MgNvfp4GemmM128N64K128Smem {
    MgNvfp4GemmM128N64K128Stage st[2];
    float epi[64][132];
};

__device__ __forceinline__ void mg_nvfp4_mma_gemm_m128n64_k128_impl(
    const unsigned char* w_codes, const unsigned char* w_scales, float scale2, const unsigned char* act_codes,
    const unsigned char* act_scales, const float* act_gscales, float* dst, unsigned int dst_row0,
    unsigned int dst_stride, unsigned int m_tile, unsigned int cols, unsigned int batch) {
    unsigned int n_base = blockIdx.x * 64u;
    if (n_base >= batch) return;
    unsigned int count = batch - n_base;
    if (count > 64u) count = 64u;
    unsigned int n_tiles_total = (count + 7u) >> 3; // 1..8

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    MgNvfp4GemmM128N64K128Smem& smem = *reinterpret_cast<MgNvfp4GemmM128N64K128Smem*>(dyn_smem);
    __shared__ float s_g0[64];
    __shared__ float s_g1[64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;     // 0..7
    unsigned int m_warp = warp & 3u;  // 0..3 -> 16+16 rows
    unsigned int n_warp = warp >> 2;  // 0..1 -> 32 tokens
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

    const unsigned char* wc_lo = w_codes + (size_t)(m_tile * 128u) * code_row_stride;
    const unsigned char* ws_lo = w_scales + (size_t)(m_tile * 128u) * scale_row_stride;
    const unsigned char* wc_hi = wc_lo + (size_t)64u * code_row_stride;
    const unsigned char* ws_hi = ws_lo + (size_t)64u * scale_row_stride;

    // 256 threads = 64 rows x 4 contiguous 16B chunks (XOR-swizzled into 16 uint32/row).
    unsigned int ar = tid >> 2; // 0..63
    unsigned int aq = tid & 3u; // 0..3
    unsigned int aq_swz = aq ^ ((ar >> 1) & 3u);
    const unsigned char* a0_ptr = wc_lo + (size_t)ar * code_row_stride + aq * 16u;
    const unsigned char* a1_ptr = wc_hi + (size_t)ar * code_row_stride + aq * 16u;

    bool b_live = ar < count;
    const unsigned char* b0_ptr = act_codes + (size_t)(n_base + (b_live ? ar : 0u)) * code_row_stride + aq * 16u;

    // tid < 128: 2 halves x 64 rows of weight scales (8B each).
    unsigned int as_h = tid >> 6; // 0..1
    unsigned int as_r = tid & 63u;
    const unsigned char* as_ptr = (tid < 128u) ? (((as_h == 0u) ? ws_lo : ws_hi) + (size_t)as_r * scale_row_stride) : nullptr;

    // tid < 192: 3 pieces x 64 tokens of activation scales (8B each; zero-filled when >= count).
    unsigned int bs_p = tid >> 6; // 0, 1, 2
    unsigned int bs_n = tid & 63u;
    bool bs_live = bs_n < count;
    const unsigned char* bs_ptr =
        (tid < 192u)
            ? (act_scales + (size_t)bs_p * piece_scale_stride + (size_t)(n_base + (bs_live ? bs_n : 0u)) * scale_row_stride)
            : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 64u;
        size_t soff = (size_t)kt * 8u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[0][ar][aq_swz * 4u], a0_ptr + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[1][ar][aq_swz * 4u], a1_ptr + coff, true);
        mg_cp_async_16(&smem.st[st_idx].b_codes[0][ar][aq_swz * 4u], b0_ptr + coff, b_live);
        mg_cp_async_16(&smem.st[st_idx].b_codes[1][ar][aq_swz * 4u], b0_ptr + piece_code_stride + coff, b_live);
        mg_cp_async_16(&smem.st[st_idx].b_codes[2][ar][aq_swz * 4u], b0_ptr + 2u * piece_code_stride + coff, b_live);
        if (tid < 128u) {
            mg_cp_async_8(&smem.st[st_idx].a_scales[as_h][as_r][0], as_ptr + soff, true);
        }
        if (tid < 192u) {
            mg_cp_async_8(&smem.st[st_idx].b_scales[bs_p][bs_n][0], bs_ptr + soff, bs_live);
        }
        mg_cp_async_commit();
    };

    float d0_hi[4][4], d0_lo[4][4], d1_hi[4][4], d1_lo[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        d0_hi[nt][0] = 0.0f; d0_hi[nt][1] = 0.0f; d0_hi[nt][2] = 0.0f; d0_hi[nt][3] = 0.0f;
        d0_lo[nt][0] = 0.0f; d0_lo[nt][1] = 0.0f; d0_lo[nt][2] = 0.0f; d0_lo[nt][3] = 0.0f;
        d1_hi[nt][0] = 0.0f; d1_hi[nt][1] = 0.0f; d1_hi[nt][2] = 0.0f; d1_hi[nt][3] = 0.0f;
        d1_lo[nt][0] = 0.0f; d1_lo[nt][1] = 0.0f; d1_lo[nt][2] = 0.0f; d1_lo[nt][3] = 0.0f;
    }

    unsigned int k_tiles = cols >> 7;
    load_stage(0u, 0u);

    unsigned int r0_smem = m_warp * 16u + g;
    unsigned int r1_smem = r0_smem + 8u;
    unsigned int n_tile_base = n_warp * 4u;

    // Precompute conflict-free XOR-swizzled ldmatrix.m8n8.x4 indices for A and B pairs.
    unsigned int r_a_ld = m_warp * 16u + (lane & 15u);
    unsigned int q_a_swz[2] = {
        ((lane >> 4) ^ ((r_a_ld >> 1) & 3u)) * 4u,
        ((2u + (lane >> 4)) ^ ((r_a_ld >> 1) & 3u)) * 4u,
    };
    unsigned int r_b_ld[2] = {
        (n_tile_base + (lane >> 4)) * 8u + (lane & 7u),
        (n_tile_base + 2u + (lane >> 4)) * 8u + (lane & 7u),
    };
    unsigned int q_b_swz[2][2] = {
        {
            (((lane >> 3) & 1u) ^ ((r_b_ld[0] >> 1) & 3u)) * 4u,
            (((lane >> 3) & 1u) ^ ((r_b_ld[1] >> 1) & 3u)) * 4u,
        },
        {
            ((2u + ((lane >> 3) & 1u)) ^ ((r_b_ld[0] >> 1) & 3u)) * 4u,
            ((2u + ((lane >> 3) & 1u)) ^ ((r_b_ld[1] >> 1) & 3u)) * 4u,
        },
    };
    unsigned int bn_s[4] = {
        (n_tile_base + 0u) * 8u + g,
        (n_tile_base + 1u) * 8u + g,
        (n_tile_base + 2u) * 8u + g,
        (n_tile_base + 3u) * 8u + g,
    };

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
        for (unsigned int sub = 0u; sub < 2u; ++sub) {
            unsigned int a00, a01, a02, a03;
            mg_ldmatrix_x4(a00, a01, a02, a03, &smem.st[cur].a_codes[0][r_a_ld][q_a_swz[sub]]);
            unsigned int sa0 = (t == 0u) ? smem.st[cur].a_scales[0][r0_smem][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[0][r1_smem][sub] : 0u);

            unsigned int a10, a11, a12, a13;
            mg_ldmatrix_x4(a10, a11, a12, a13, &smem.st[cur].a_codes[1][r_a_ld][q_a_swz[sub]]);
            unsigned int sa1 = (t == 0u) ? smem.st[cur].a_scales[1][r0_smem][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[1][r1_smem][sub] : 0u);

#pragma unroll
            for (unsigned int pair = 0u; pair < 2u; ++pair) {
                unsigned int nt0 = pair * 2u;
                unsigned int nt1 = nt0 + 1u;
                unsigned int b0a, b1a, b0b, b1b;

                mg_ldmatrix_x4(b0a, b1a, b0b, b1b, &smem.st[cur].b_codes[0][r_b_ld[pair]][q_b_swz[sub][pair]]);
                unsigned int sba = (t == 0u) ? smem.st[cur].b_scales[0][bn_s[nt0]][sub] : 0u;
                unsigned int sbb = (t == 0u) ? smem.st[cur].b_scales[0][bn_s[nt1]][sub] : 0u;
                mg_mma_nvfp4_m16n8k64(d0_hi[nt0][0], d0_hi[nt0][1], d0_hi[nt0][2], d0_hi[nt0][3], a00, a01, a02, a03,
                                      b0a, b1a, sa0, sba);
                mg_mma_nvfp4_m16n8k64(d1_hi[nt0][0], d1_hi[nt0][1], d1_hi[nt0][2], d1_hi[nt0][3], a10, a11, a12, a13,
                                      b0a, b1a, sa1, sba);
                mg_mma_nvfp4_m16n8k64(d0_hi[nt1][0], d0_hi[nt1][1], d0_hi[nt1][2], d0_hi[nt1][3], a00, a01, a02, a03,
                                      b0b, b1b, sa0, sbb);
                mg_mma_nvfp4_m16n8k64(d1_hi[nt1][0], d1_hi[nt1][1], d1_hi[nt1][2], d1_hi[nt1][3], a10, a11, a12, a13,
                                      b0b, b1b, sa1, sbb);

                mg_ldmatrix_x4(b0a, b1a, b0b, b1b, &smem.st[cur].b_codes[1][r_b_ld[pair]][q_b_swz[sub][pair]]);
                sba = (t == 0u) ? smem.st[cur].b_scales[1][bn_s[nt0]][sub] : 0u;
                sbb = (t == 0u) ? smem.st[cur].b_scales[1][bn_s[nt1]][sub] : 0u;
                mg_mma_nvfp4_m16n8k64(d0_lo[nt0][0], d0_lo[nt0][1], d0_lo[nt0][2], d0_lo[nt0][3], a00, a01, a02, a03,
                                      b0a, b1a, sa0, sba);
                mg_mma_nvfp4_m16n8k64(d1_lo[nt0][0], d1_lo[nt0][1], d1_lo[nt0][2], d1_lo[nt0][3], a10, a11, a12, a13,
                                      b0a, b1a, sa1, sba);
                mg_mma_nvfp4_m16n8k64(d0_lo[nt1][0], d0_lo[nt1][1], d0_lo[nt1][2], d0_lo[nt1][3], a00, a01, a02, a03,
                                      b0b, b1b, sa0, sbb);
                mg_mma_nvfp4_m16n8k64(d1_lo[nt1][0], d1_lo[nt1][1], d1_lo[nt1][2], d1_lo[nt1][3], a10, a11, a12, a13,
                                      b0b, b1b, sa1, sbb);

                mg_ldmatrix_x4(b0a, b1a, b0b, b1b, &smem.st[cur].b_codes[2][r_b_ld[pair]][q_b_swz[sub][pair]]);
                sba = (t == 0u) ? smem.st[cur].b_scales[2][bn_s[nt0]][sub] : 0u;
                sbb = (t == 0u) ? smem.st[cur].b_scales[2][bn_s[nt1]][sub] : 0u;
                mg_mma_nvfp4_m16n8k64(d0_lo[nt0][0], d0_lo[nt0][1], d0_lo[nt0][2], d0_lo[nt0][3], a00, a01, a02, a03,
                                      b0a, b1a, sa0, sba);
                mg_mma_nvfp4_m16n8k64(d1_lo[nt0][0], d1_lo[nt0][1], d1_lo[nt0][2], d1_lo[nt0][3], a10, a11, a12, a13,
                                      b0a, b1a, sa1, sba);
                mg_mma_nvfp4_m16n8k64(d0_lo[nt1][0], d0_lo[nt1][1], d0_lo[nt1][2], d0_lo[nt1][3], a00, a01, a02, a03,
                                      b0b, b1b, sa0, sbb);
                mg_mma_nvfp4_m16n8k64(d1_lo[nt1][0], d1_lo[nt1][1], d1_lo[nt1][2], d1_lo[nt1][3], a10, a11, a12, a13,
                                      b0b, b1b, sa1, sbb);
            }
        }
        __syncthreads();
    }

    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
#pragma unroll
    for (unsigned int nt = 0u; nt < 4u; ++nt) {
        unsigned int g_nt = n_tile_base + nt;
        if (g_nt < n_tiles_total) {
            unsigned int col0 = g_nt * 8u + c0_base;
            unsigned int col1 = g_nt * 8u + c1_base;
            if (col0 < count) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                smem.epi[col0][r0_smem] = (d0_hi[nt][0] * g0 + d0_lo[nt][0] * g1) * scale2;
                smem.epi[col0][r1_smem] = (d0_hi[nt][2] * g0 + d0_lo[nt][2] * g1) * scale2;
                smem.epi[col0][64u + r0_smem] = (d1_hi[nt][0] * g0 + d1_lo[nt][0] * g1) * scale2;
                smem.epi[col0][64u + r1_smem] = (d1_hi[nt][2] * g0 + d1_lo[nt][2] * g1) * scale2;
            }
            if (col1 < count) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.epi[col1][r0_smem] = (d0_hi[nt][1] * g0 + d0_lo[nt][1] * g1) * scale2;
                smem.epi[col1][r1_smem] = (d0_hi[nt][3] * g0 + d0_lo[nt][3] * g1) * scale2;
                smem.epi[col1][64u + r0_smem] = (d1_hi[nt][1] * g0 + d1_lo[nt][1] * g1) * scale2;
                smem.epi[col1][64u + r1_smem] = (d1_hi[nt][3] * g0 + d1_lo[nt][3] * g1) * scale2;
            }
        }
    }
    __syncthreads();

    // Coalesced float4 output store: 256 threads = 8 rows x 32 float4s (128 floats per row).
    unsigned int r_vec = (tid & 31u) * 4u;
    unsigned int row_base = dst_row0 + r_vec;
    for (unsigned int ln = tid >> 5; ln < count; ln += 8u) {
        float4 out_v = *reinterpret_cast<const float4*>(&smem.epi[ln][r_vec]);
        *reinterpret_cast<float4*>(dst + (size_t)(n_base + ln) * dst_stride + row_base) = out_v;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_nvfp4_mma_gemm_m128n64_k128(
    const unsigned char* w_codes, const unsigned char* w_scales, float scale2, const unsigned char* act_codes,
    const unsigned char* act_scales, const float* act_gscales, float* y, unsigned int rows, unsigned int cols,
    unsigned int batch) {
    unsigned int m_tile = blockIdx.y;
    mg_nvfp4_mma_gemm_m128n64_k128_impl(w_codes, w_scales, scale2, act_codes, act_scales, act_gscales, y, m_tile * 128u,
                                        rows, m_tile, cols, batch);
}

extern "C" __global__ __launch_bounds__(256, 2) void mg_nvfp4_mma_gemm_m128n64_k128_qkvg(
    const unsigned char* w_codes, const unsigned char* w_scales, float q_scale2, float k_scale2, float v_scale2,
    float g_scale2, const unsigned char* act_codes, const unsigned char* act_scales, const float* act_gscales,
    float* y_q, float* y_k, float* y_v, float* y_g, unsigned int q_dim, unsigned int kv_dim, unsigned int cols,
    unsigned int batch) {
    unsigned int m_tile = blockIdx.y;
    unsigned int global_row0 = m_tile * 128u;
    float* dst;
    unsigned int dst_row0;
    unsigned int dst_stride;
    float scale2;
    if (global_row0 < q_dim) {
        dst = y_q;
        dst_row0 = global_row0;
        dst_stride = q_dim;
        scale2 = q_scale2;
    } else if (global_row0 < q_dim + kv_dim) {
        dst = y_k;
        dst_row0 = global_row0 - q_dim;
        dst_stride = kv_dim;
        scale2 = k_scale2;
    } else if (global_row0 < q_dim + 2u * kv_dim) {
        dst = y_v;
        dst_row0 = global_row0 - (q_dim + kv_dim);
        dst_stride = kv_dim;
        scale2 = v_scale2;
    } else {
        dst = y_g;
        dst_row0 = global_row0 - (q_dim + 2u * kv_dim);
        dst_stride = q_dim;
        scale2 = g_scale2;
    }
    mg_nvfp4_mma_gemm_m128n64_k128_impl(w_codes, w_scales, scale2, act_codes, act_scales, act_gscales, dst, dst_row0,
                                        dst_stride, m_tile, cols, batch);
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
// Grid: (ceil(batch / 64), inter / 64, 1), Block: (256, 1, 1).
// Swizzled so all N-tiles of the same M-tile run concurrently and share weights in L2.
extern "C" __global__ void mg_nvfp4_mma_gate_up_swiglu(const unsigned char* gate_codes,
                                                       const unsigned char* gate_scales, float gate_scale2,
                                                       const unsigned char* up_codes, const unsigned char* up_scales,
                                                       float up_scale2, const unsigned char* act_codes,
                                                       const unsigned char* act_scales, const float* act_gscales,
                                                       float* gated, unsigned int inter, unsigned int cols,
                                                       unsigned int batch) {
    unsigned int m_tile = blockIdx.y;
    unsigned int n_base = blockIdx.x * 64u;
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

// 64-byte-burst (K_TILE = 128, M = 64, N = 32) L2-swizzled 2-stage cp.async fused NVFP4 MMA
// gate + up + SwiGLU using 3-piece residual activations (`39.4 KB < 48 KB` static smem, 128 threads).
// Each warp computes BOTH gate and up for 16 rows x up to 32 tokens, reusing every activation B
// fragment from smem across both MMAs (2x fewer LDS instructions) while L2-sharing weights across N.
// Requires `inter % 64 == 0`, `cols % 128 == 0`.
// Grid: (ceil(batch / 32), inter / 64, 1), Block: (128, 1, 1).
template <int PIECES>
struct MgNvfp4GateUpK128Stage {
    unsigned int a_codes[2][64][20];
    unsigned int a_scales[2][64][2];
    unsigned int b_codes[PIECES][32][20];
    unsigned int b_scales[PIECES][32][2];
};
template <int PIECES>
union MgNvfp4GateUpK128Smem {
    MgNvfp4GateUpK128Stage<PIECES> st[2];
    MgNvfp4GateUpEpi epi;
};

template <int PIECES>
__device__ __forceinline__ void mg_nvfp4_mma_gate_up_swiglu_k128_impl(
    const unsigned char* gate_codes, const unsigned char* gate_scales, float gate_scale2, const unsigned char* up_codes,
    const unsigned char* up_scales, float up_scale2, const unsigned char* act_codes, const unsigned char* act_scales,
    const float* act_gscales, float* gated, unsigned int inter, unsigned int cols, unsigned int batch) {
    unsigned int m_tile = blockIdx.y;
    unsigned int n_base = blockIdx.x * 32u;
    if (n_base >= batch) return;
    unsigned int count = batch - n_base;
    if (count > 32u) count = 32u;
    unsigned int n_tiles = (count + 7u) >> 3; // 1..4
    unsigned int active_n = n_tiles << 3;

    __shared__ alignas(16) MgNvfp4GateUpK128Smem<PIECES> smem;
    __shared__ float s_g0[32];
    __shared__ float s_g1[32];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5; // 0..3 -> 16 rows each
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 32u) {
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

    // 128 threads = 32 rows x 4 contiguous 16B chunks (64B burst/row).
    unsigned int ar0 = tid >> 2; // 0..31
    unsigned int aq = tid & 3u;  // 0..3
    const unsigned char* g_ptr0 = gc_base + (size_t)ar0 * code_row_stride + aq * 16u;
    const unsigned char* g_ptr1 = gc_base + (size_t)(ar0 + 32u) * code_row_stride + aq * 16u;
    const unsigned char* u_ptr0 = uc_base + (size_t)ar0 * code_row_stride + aq * 16u;
    const unsigned char* u_ptr1 = uc_base + (size_t)(ar0 + 32u) * code_row_stride + aq * 16u;

    bool b_active = ar0 < active_n;
    bool b_live = ar0 < count;
    const unsigned char* b0_ptr = act_codes + (size_t)(n_base + (b_live ? ar0 : 0u)) * code_row_stride + aq * 16u;

    // 128 threads = {gate, up} x 64 rows x 8B scales; tid < PIECES * 32 also loads PIECES x 32 act rows x 8B scales.
    unsigned int as_m = tid >> 6;
    unsigned int as_r = tid & 63u;
    const unsigned char* as_ptr = ((as_m == 0u) ? gs_base : us_base) + (size_t)as_r * scale_row_stride;

    unsigned int bs_p = tid >> 5;
    unsigned int bs_n = tid & 31u;
    bool bs_active = (tid < (unsigned int)(PIECES * 32)) && (bs_n < active_n);
    bool bs_live = bs_n < count;
    const unsigned char* bs_ptr =
        bs_active
            ? (act_scales + (size_t)bs_p * piece_scale_stride + (size_t)(n_base + (bs_live ? bs_n : 0u)) * scale_row_stride)
            : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 64u;
        size_t soff = (size_t)kt * 8u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[0][ar0][aq * 4u], g_ptr0 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[0][ar0 + 32u][aq * 4u], g_ptr1 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[1][ar0][aq * 4u], u_ptr0 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[1][ar0 + 32u][aq * 4u], u_ptr1 + coff, true);
        if (b_active) {
            mg_cp_async_16(&smem.st[st_idx].b_codes[0][ar0][aq * 4u], b0_ptr + coff, b_live);
            mg_cp_async_16(&smem.st[st_idx].b_codes[1][ar0][aq * 4u], b0_ptr + piece_code_stride + coff, b_live);
            if constexpr (PIECES == 3) {
                mg_cp_async_16(&smem.st[st_idx].b_codes[2][ar0][aq * 4u], b0_ptr + 2u * piece_code_stride + coff,
                               b_live);
            }
        }
        mg_cp_async_8(&smem.st[st_idx].a_scales[as_m][as_r][0], as_ptr + soff, true);
        if (bs_active) {
            mg_cp_async_8(&smem.st[st_idx].b_scales[bs_p][bs_n][0], bs_ptr + soff, bs_live);
        }
        mg_cp_async_commit();
    };

    float dg_hi[4][4], dg_lo[4][4], du_hi[4][4], du_lo[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        dg_hi[nt][0] = 0.0f; dg_hi[nt][1] = 0.0f; dg_hi[nt][2] = 0.0f; dg_hi[nt][3] = 0.0f;
        dg_lo[nt][0] = 0.0f; dg_lo[nt][1] = 0.0f; dg_lo[nt][2] = 0.0f; dg_lo[nt][3] = 0.0f;
        du_hi[nt][0] = 0.0f; du_hi[nt][1] = 0.0f; du_hi[nt][2] = 0.0f; du_hi[nt][3] = 0.0f;
        du_lo[nt][0] = 0.0f; du_lo[nt][1] = 0.0f; du_lo[nt][2] = 0.0f; du_lo[nt][3] = 0.0f;
    }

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
        for (unsigned int sub = 0u; sub < 2u; ++sub) {
            unsigned int sc = sub * 8u;
            unsigned int ga0 = smem.st[cur].a_codes[0][r0_smem][sc + t];
            unsigned int ga1 = smem.st[cur].a_codes[0][r1_smem][sc + t];
            unsigned int ga2 = smem.st[cur].a_codes[0][r0_smem][sc + 4u + t];
            unsigned int ga3 = smem.st[cur].a_codes[0][r1_smem][sc + 4u + t];
            unsigned int gsa = (t == 0u) ? smem.st[cur].a_scales[0][r0_smem][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[0][r1_smem][sub] : 0u);

            unsigned int ua0 = smem.st[cur].a_codes[1][r0_smem][sc + t];
            unsigned int ua1 = smem.st[cur].a_codes[1][r1_smem][sc + t];
            unsigned int ua2 = smem.st[cur].a_codes[1][r0_smem][sc + 4u + t];
            unsigned int ua3 = smem.st[cur].a_codes[1][r1_smem][sc + 4u + t];
            unsigned int usa = (t == 0u) ? smem.st[cur].a_scales[1][r0_smem][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[1][r1_smem][sub] : 0u);

#pragma unroll
            for (unsigned int nt = 0u; nt < 4u; ++nt) {
                if (nt < n_tiles) {
                    unsigned int bn = nt * 8u + g;
                    unsigned int b0 = smem.st[cur].b_codes[0][bn][sc + t];
                    unsigned int b1 = smem.st[cur].b_codes[0][bn][sc + 4u + t];
                    unsigned int sb = (t == 0u) ? smem.st[cur].b_scales[0][bn][sub] : 0u;
                    mg_mma_nvfp4_m16n8k64(dg_hi[nt][0], dg_hi[nt][1], dg_hi[nt][2], dg_hi[nt][3], ga0, ga1, ga2, ga3,
                                          b0, b1, gsa, sb);
                    mg_mma_nvfp4_m16n8k64(du_hi[nt][0], du_hi[nt][1], du_hi[nt][2], du_hi[nt][3], ua0, ua1, ua2, ua3,
                                          b0, b1, usa, sb);

                    unsigned int b0_1 = smem.st[cur].b_codes[1][bn][sc + t];
                    unsigned int b1_1 = smem.st[cur].b_codes[1][bn][sc + 4u + t];
                    unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn][sub] : 0u;
                    mg_mma_nvfp4_m16n8k64(dg_lo[nt][0], dg_lo[nt][1], dg_lo[nt][2], dg_lo[nt][3], ga0, ga1, ga2, ga3,
                                          b0_1, b1_1, gsa, sb_1);
                    mg_mma_nvfp4_m16n8k64(du_lo[nt][0], du_lo[nt][1], du_lo[nt][2], du_lo[nt][3], ua0, ua1, ua2, ua3,
                                          b0_1, b1_1, usa, sb_1);

                    if constexpr (PIECES == 3) {
                        unsigned int b0_2 = smem.st[cur].b_codes[2][bn][sc + t];
                        unsigned int b1_2 = smem.st[cur].b_codes[2][bn][sc + 4u + t];
                        unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn][sub] : 0u;
                        mg_mma_nvfp4_m16n8k64(dg_lo[nt][0], dg_lo[nt][1], dg_lo[nt][2], dg_lo[nt][3], ga0, ga1, ga2,
                                              ga3, b0_2, b1_2, gsa, sb_2);
                        mg_mma_nvfp4_m16n8k64(du_lo[nt][0], du_lo[nt][1], du_lo[nt][2], du_lo[nt][3], ua0, ua1, ua2,
                                              ua3, b0_2, b1_2, usa, sb_2);
                    }
                }
            }
        }
        __syncthreads();
    }

    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
#pragma unroll
    for (unsigned int nt = 0u; nt < 4u; ++nt) {
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < count) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                smem.epi.gate[col0][r0_smem] = (dg_hi[nt][0] * g0 + dg_lo[nt][0] * g1) * gate_scale2;
                smem.epi.gate[col0][r1_smem] = (dg_hi[nt][2] * g0 + dg_lo[nt][2] * g1) * gate_scale2;
                smem.epi.up[col0][r0_smem] = (du_hi[nt][0] * g0 + du_lo[nt][0] * g1) * up_scale2;
                smem.epi.up[col0][r1_smem] = (du_hi[nt][2] * g0 + du_lo[nt][2] * g1) * up_scale2;
            }
            if (col1 < count) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.epi.gate[col1][r0_smem] = (dg_hi[nt][1] * g0 + dg_lo[nt][1] * g1) * gate_scale2;
                smem.epi.gate[col1][r1_smem] = (dg_hi[nt][3] * g0 + dg_lo[nt][3] * g1) * gate_scale2;
                smem.epi.up[col1][r0_smem] = (du_hi[nt][1] * g0 + du_lo[nt][1] * g1) * up_scale2;
                smem.epi.up[col1][r1_smem] = (du_hi[nt][3] * g0 + du_lo[nt][3] * g1) * up_scale2;
            }
        }
    }
    __syncthreads();

    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    for (unsigned int ln = tid >> 4; ln < count; ln += 8u) {
        float4 gv = *reinterpret_cast<const float4*>(&smem.epi.gate[ln][r_vec]);
        float4 uv = *reinterpret_cast<const float4*>(&smem.epi.up[ln][r_vec]);
        float4 out_v = make_float4((gv.x / (1.0f + expf(-gv.x))) * uv.x, (gv.y / (1.0f + expf(-gv.y))) * uv.y,
                                   (gv.z / (1.0f + expf(-gv.z))) * uv.z, (gv.w / (1.0f + expf(-gv.w))) * uv.w);
        *reinterpret_cast<float4*>(gated + (size_t)(n_base + ln) * inter + row_base) = out_v;
    }
}

extern "C" __global__ void mg_nvfp4_mma_gate_up_swiglu_k128(const unsigned char* gate_codes,
                                                            const unsigned char* gate_scales, float gate_scale2,
                                                            const unsigned char* up_codes,
                                                            const unsigned char* up_scales, float up_scale2,
                                                            const unsigned char* act_codes,
                                                            const unsigned char* act_scales, const float* act_gscales,
                                                            float* gated, unsigned int inter, unsigned int cols,
                                                            unsigned int batch) {
    mg_nvfp4_mma_gate_up_swiglu_k128_impl<3>(gate_codes, gate_scales, gate_scale2, up_codes, up_scales, up_scale2,
                                             act_codes, act_scales, act_gscales, gated, inter, cols, batch);
}

// 256-thread 2-stage XOR-swizzled dynamic-smem (46,080 B -> 2 CTAs/SM = 16 warps/SM on GB10)
// fused NVFP4 MMA gate + up + SwiGLU with `ldmatrix.m8n8.x4` for prefill (`batch > 32`,
// `inter % 64 == 0`, `cols % 128 == 0`).
// Grid: (ceil(batch / 64), inter / 64, 1), Block: (256, 1, 1), Dynamic smem: 46,080 B.
struct MgNvfp4GateUpN64Epi {
    float gate[64][68];
    float up[64][68];
};
union MgNvfp4GateUpN64K128Smem {
    MgNvfp4GemmM128N64K128Stage st[2];
    MgNvfp4GateUpN64Epi epi;
};

extern "C" __global__ __launch_bounds__(256, 2) void mg_nvfp4_mma_gate_up_swiglu_n64_k128(
    const unsigned char* gate_codes, const unsigned char* gate_scales, float gate_scale2,
    const unsigned char* up_codes, const unsigned char* up_scales, float up_scale2, const unsigned char* act_codes,
    const unsigned char* act_scales, const float* act_gscales, float* gated, unsigned int inter, unsigned int cols,
    unsigned int batch) {
    unsigned int m_tile = blockIdx.y;
    unsigned int n_base = blockIdx.x * 64u;
    if (n_base >= batch) return;
    unsigned int count = batch - n_base;
    if (count > 64u) count = 64u;
    unsigned int n_tiles_total = (count + 7u) >> 3;

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    MgNvfp4GateUpN64K128Smem& smem = *reinterpret_cast<MgNvfp4GateUpN64K128Smem*>(dyn_smem);
    __shared__ float s_g0[64];
    __shared__ float s_g1[64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int m_warp = warp & 3u;
    unsigned int n_warp = warp >> 2;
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

    unsigned int ar = tid >> 2;
    unsigned int aq = tid & 3u;
    unsigned int aq_swz = aq ^ ((ar >> 1) & 3u);
    const unsigned char* g_ptr = gc_base + (size_t)ar * code_row_stride + aq * 16u;
    const unsigned char* u_ptr = uc_base + (size_t)ar * code_row_stride + aq * 16u;

    bool b_live = ar < count;
    const unsigned char* b0_ptr = act_codes + (size_t)(n_base + (b_live ? ar : 0u)) * code_row_stride + aq * 16u;

    unsigned int as_m = tid >> 6;
    unsigned int as_r = tid & 63u;
    const unsigned char* as_ptr =
        (tid < 128u) ? (((as_m == 0u) ? gs_base : us_base) + (size_t)as_r * scale_row_stride) : nullptr;

    unsigned int bs_p = tid >> 6;
    unsigned int bs_n = tid & 63u;
    bool bs_live = bs_n < count;
    const unsigned char* bs_ptr =
        (tid < 192u)
            ? (act_scales + (size_t)bs_p * piece_scale_stride + (size_t)(n_base + (bs_live ? bs_n : 0u)) * scale_row_stride)
            : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 64u;
        size_t soff = (size_t)kt * 8u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[0][ar][aq_swz * 4u], g_ptr + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[1][ar][aq_swz * 4u], u_ptr + coff, true);
        mg_cp_async_16(&smem.st[st_idx].b_codes[0][ar][aq_swz * 4u], b0_ptr + coff, b_live);
        mg_cp_async_16(&smem.st[st_idx].b_codes[1][ar][aq_swz * 4u], b0_ptr + piece_code_stride + coff, b_live);
        mg_cp_async_16(&smem.st[st_idx].b_codes[2][ar][aq_swz * 4u], b0_ptr + 2u * piece_code_stride + coff, b_live);
        if (tid < 128u) {
            mg_cp_async_8(&smem.st[st_idx].a_scales[as_m][as_r][0], as_ptr + soff, true);
        }
        if (tid < 192u) {
            mg_cp_async_8(&smem.st[st_idx].b_scales[bs_p][bs_n][0], bs_ptr + soff, bs_live);
        }
        mg_cp_async_commit();
    };

    float dg_hi[4][4], dg_lo[4][4], du_hi[4][4], du_lo[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        dg_hi[nt][0] = 0.0f; dg_hi[nt][1] = 0.0f; dg_hi[nt][2] = 0.0f; dg_hi[nt][3] = 0.0f;
        dg_lo[nt][0] = 0.0f; dg_lo[nt][1] = 0.0f; dg_lo[nt][2] = 0.0f; dg_lo[nt][3] = 0.0f;
        du_hi[nt][0] = 0.0f; du_hi[nt][1] = 0.0f; du_hi[nt][2] = 0.0f; du_hi[nt][3] = 0.0f;
        du_lo[nt][0] = 0.0f; du_lo[nt][1] = 0.0f; du_lo[nt][2] = 0.0f; du_lo[nt][3] = 0.0f;
    }

    unsigned int k_tiles = cols >> 7;
    load_stage(0u, 0u);

    unsigned int r0_smem = m_warp * 16u + g;
    unsigned int r1_smem = r0_smem + 8u;
    unsigned int n_tile_base = n_warp * 4u;

    unsigned int r_a_ld = m_warp * 16u + (lane & 15u);
    unsigned int q_a_swz[2] = {
        ((lane >> 4) ^ ((r_a_ld >> 1) & 3u)) * 4u,
        ((2u + (lane >> 4)) ^ ((r_a_ld >> 1) & 3u)) * 4u,
    };
    unsigned int r_b_ld[2] = {
        (n_tile_base + (lane >> 4)) * 8u + (lane & 7u),
        (n_tile_base + 2u + (lane >> 4)) * 8u + (lane & 7u),
    };
    unsigned int q_b_swz[2][2] = {
        {
            (((lane >> 3) & 1u) ^ ((r_b_ld[0] >> 1) & 3u)) * 4u,
            (((lane >> 3) & 1u) ^ ((r_b_ld[1] >> 1) & 3u)) * 4u,
        },
        {
            ((2u + ((lane >> 3) & 1u)) ^ ((r_b_ld[0] >> 1) & 3u)) * 4u,
            ((2u + ((lane >> 3) & 1u)) ^ ((r_b_ld[1] >> 1) & 3u)) * 4u,
        },
    };
    unsigned int bn_s[4] = {
        (n_tile_base + 0u) * 8u + g,
        (n_tile_base + 1u) * 8u + g,
        (n_tile_base + 2u) * 8u + g,
        (n_tile_base + 3u) * 8u + g,
    };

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
        for (unsigned int sub = 0u; sub < 2u; ++sub) {
            unsigned int ga0, ga1, ga2, ga3;
            mg_ldmatrix_x4(ga0, ga1, ga2, ga3, &smem.st[cur].a_codes[0][r_a_ld][q_a_swz[sub]]);
            unsigned int gsa = (t == 0u) ? smem.st[cur].a_scales[0][r0_smem][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[0][r1_smem][sub] : 0u);

            unsigned int ua0, ua1, ua2, ua3;
            mg_ldmatrix_x4(ua0, ua1, ua2, ua3, &smem.st[cur].a_codes[1][r_a_ld][q_a_swz[sub]]);
            unsigned int usa = (t == 0u) ? smem.st[cur].a_scales[1][r0_smem][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[1][r1_smem][sub] : 0u);

#pragma unroll
            for (unsigned int pair = 0u; pair < 2u; ++pair) {
                unsigned int nt0 = pair * 2u;
                unsigned int nt1 = nt0 + 1u;
                unsigned int b0a, b1a, b0b, b1b;

                mg_ldmatrix_x4(b0a, b1a, b0b, b1b, &smem.st[cur].b_codes[0][r_b_ld[pair]][q_b_swz[sub][pair]]);
                unsigned int sba = (t == 0u) ? smem.st[cur].b_scales[0][bn_s[nt0]][sub] : 0u;
                unsigned int sbb = (t == 0u) ? smem.st[cur].b_scales[0][bn_s[nt1]][sub] : 0u;
                mg_mma_nvfp4_m16n8k64(dg_hi[nt0][0], dg_hi[nt0][1], dg_hi[nt0][2], dg_hi[nt0][3], ga0, ga1, ga2, ga3,
                                      b0a, b1a, gsa, sba);
                mg_mma_nvfp4_m16n8k64(du_hi[nt0][0], du_hi[nt0][1], du_hi[nt0][2], du_hi[nt0][3], ua0, ua1, ua2, ua3,
                                      b0a, b1a, usa, sba);
                mg_mma_nvfp4_m16n8k64(dg_hi[nt1][0], dg_hi[nt1][1], dg_hi[nt1][2], dg_hi[nt1][3], ga0, ga1, ga2, ga3,
                                      b0b, b1b, gsa, sbb);
                mg_mma_nvfp4_m16n8k64(du_hi[nt1][0], du_hi[nt1][1], du_hi[nt1][2], du_hi[nt1][3], ua0, ua1, ua2, ua3,
                                      b0b, b1b, usa, sbb);

                mg_ldmatrix_x4(b0a, b1a, b0b, b1b, &smem.st[cur].b_codes[1][r_b_ld[pair]][q_b_swz[sub][pair]]);
                sba = (t == 0u) ? smem.st[cur].b_scales[1][bn_s[nt0]][sub] : 0u;
                sbb = (t == 0u) ? smem.st[cur].b_scales[1][bn_s[nt1]][sub] : 0u;
                mg_mma_nvfp4_m16n8k64(dg_lo[nt0][0], dg_lo[nt0][1], dg_lo[nt0][2], dg_lo[nt0][3], ga0, ga1, ga2, ga3,
                                      b0a, b1a, gsa, sba);
                mg_mma_nvfp4_m16n8k64(du_lo[nt0][0], du_lo[nt0][1], du_lo[nt0][2], du_lo[nt0][3], ua0, ua1, ua2, ua3,
                                      b0a, b1a, usa, sba);
                mg_mma_nvfp4_m16n8k64(dg_lo[nt1][0], dg_lo[nt1][1], dg_lo[nt1][2], dg_lo[nt1][3], ga0, ga1, ga2, ga3,
                                      b0b, b1b, gsa, sbb);
                mg_mma_nvfp4_m16n8k64(du_lo[nt1][0], du_lo[nt1][1], du_lo[nt1][2], du_lo[nt1][3], ua0, ua1, ua2, ua3,
                                      b0b, b1b, usa, sbb);

                mg_ldmatrix_x4(b0a, b1a, b0b, b1b, &smem.st[cur].b_codes[2][r_b_ld[pair]][q_b_swz[sub][pair]]);
                sba = (t == 0u) ? smem.st[cur].b_scales[2][bn_s[nt0]][sub] : 0u;
                sbb = (t == 0u) ? smem.st[cur].b_scales[2][bn_s[nt1]][sub] : 0u;
                mg_mma_nvfp4_m16n8k64(dg_lo[nt0][0], dg_lo[nt0][1], dg_lo[nt0][2], dg_lo[nt0][3], ga0, ga1, ga2, ga3,
                                      b0a, b1a, gsa, sba);
                mg_mma_nvfp4_m16n8k64(du_lo[nt0][0], du_lo[nt0][1], du_lo[nt0][2], du_lo[nt0][3], ua0, ua1, ua2, ua3,
                                      b0a, b1a, usa, sba);
                mg_mma_nvfp4_m16n8k64(dg_lo[nt1][0], dg_lo[nt1][1], dg_lo[nt1][2], dg_lo[nt1][3], ga0, ga1, ga2, ga3,
                                      b0b, b1b, gsa, sbb);
                mg_mma_nvfp4_m16n8k64(du_lo[nt1][0], du_lo[nt1][1], du_lo[nt1][2], du_lo[nt1][3], ua0, ua1, ua2, ua3,
                                      b0b, b1b, usa, sbb);
            }
        }
        __syncthreads();
    }

    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
#pragma unroll
    for (unsigned int nt = 0u; nt < 4u; ++nt) {
        unsigned int g_nt = n_tile_base + nt;
        if (g_nt < n_tiles_total) {
            unsigned int col0 = g_nt * 8u + c0_base;
            unsigned int col1 = g_nt * 8u + c1_base;
            if (col0 < count) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                smem.epi.gate[col0][r0_smem] = (dg_hi[nt][0] * g0 + dg_lo[nt][0] * g1) * gate_scale2;
                smem.epi.gate[col0][r1_smem] = (dg_hi[nt][2] * g0 + dg_lo[nt][2] * g1) * gate_scale2;
                smem.epi.up[col0][r0_smem] = (du_hi[nt][0] * g0 + du_lo[nt][0] * g1) * up_scale2;
                smem.epi.up[col0][r1_smem] = (du_hi[nt][2] * g0 + du_lo[nt][2] * g1) * up_scale2;
            }
            if (col1 < count) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.epi.gate[col1][r0_smem] = (dg_hi[nt][1] * g0 + dg_lo[nt][1] * g1) * gate_scale2;
                smem.epi.gate[col1][r1_smem] = (dg_hi[nt][3] * g0 + dg_lo[nt][3] * g1) * gate_scale2;
                smem.epi.up[col1][r0_smem] = (du_hi[nt][1] * g0 + du_lo[nt][1] * g1) * up_scale2;
                smem.epi.up[col1][r1_smem] = (du_hi[nt][3] * g0 + du_lo[nt][3] * g1) * up_scale2;
            }
        }
    }
    __syncthreads();

    // Coalesced float4 output store: 256 threads = 16 rows x 16 float4s (64 floats per row).
    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    for (unsigned int ln = tid >> 4; ln < count; ln += 16u) {
        float4 gv = *reinterpret_cast<const float4*>(&smem.epi.gate[ln][r_vec]);
        float4 uv = *reinterpret_cast<const float4*>(&smem.epi.up[ln][r_vec]);
        float4 out_v = make_float4((gv.x / (1.0f + expf(-gv.x))) * uv.x, (gv.y / (1.0f + expf(-gv.y))) * uv.y,
                                   (gv.z / (1.0f + expf(-gv.z))) * uv.z, (gv.w / (1.0f + expf(-gv.w))) * uv.w);
        *reinterpret_cast<float4*>(gated + (size_t)(n_base + ln) * inter + row_base) = out_v;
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
    unsigned int bp = tid >> 5;            // 0, 1, 2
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

// High-bandwidth 256-byte-burst (K_TILE = 512) 2-stage cp.async NVFP4 MMA GEMM for `batch <= 16`.
// Each 128-thread CTA (4 warps) computes 16 output rows with 4-way in-CTA split-K:
// 16 adjacent threads load 256 contiguous weight bytes per row (two full 128B cache lines) via
// `cp.async.cg`, while the small `batch <= 16` activation buffer (~60 KB across K) broadcasts from
// L1/L2 via `__ldg`. Total smem is only 9.7 KB (vs 22.5 KB), giving high occupancy and ~200+ GB/s.
// Requires `rows % 16 == 0`, `cols % 512 == 0`, `1 <= batch <= 16`.
// Grid: (rows / 16, 1, 1), Block: (128, 1, 1).
struct MgNvfp4GemmB16K512Stage {
    unsigned int a_codes[16][68]; // 256 bytes (64 u32s) + 4 u32 pad -> 16B aligned, 0 bank conflicts
    unsigned int a_scales[16][8];
};
union MgNvfp4GemmB16K512Smem {
    MgNvfp4GemmB16K512Stage st[3]; // 3-stage cp.async pipeline (14.5 KB smem)
    float red[4][16][20]; // 4 warps x 16 batch cols x 16 rows (+4 pad) = 5.1 KB
};

// Core K_TILE=512 3-stage cp.async NVFP4 MMA compute for `batch <= 16`, leaving 4-way split-K
// partial sums in `smem.red[0..3][ln][0..15]` ready for either dense writeout or fused argmax.
template <int PIECES>
__device__ __forceinline__ void mg_nvfp4_mma_gemm_b16_k128_core(
    MgNvfp4GemmB16K512Smem& smem, const unsigned char* w_codes, const unsigned char* w_scales, float scale2,
    const unsigned char* act_codes, const unsigned char* act_scales, const float* act_gscales, unsigned int m_tile,
    unsigned int cols, unsigned int batch) {
    unsigned int n_tiles = (batch + 7u) >> 3;
    __shared__ float s_g0[16];
    __shared__ float s_g1[16];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5; // 0..3 (split-K slice of 128 elements each)
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 16u) {
        bool live = tid < batch;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tid] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tid + 1u] : 0.0f;
    }

    size_t code_row_stride = cols >> 1;  // bytes per row
    size_t scale_row_stride = cols >> 4; // bytes per row
    size_t code_u32_stride = cols >> 3;  // u32s per row
    size_t scale_u32_stride = cols >> 6; // u32s per row
    size_t piece_code_u32 = (size_t)batch * code_u32_stride;
    size_t piece_scale_u32 = (size_t)batch * scale_u32_stride;

    const unsigned char* wc_base = w_codes + (size_t)(m_tile * 16u) * code_row_stride;
    const unsigned char* ws_base = w_scales + (size_t)(m_tile * 16u) * scale_row_stride;

    // 128 threads = 8 rows x 16 contiguous 16B chunks (256 contiguous bytes/row); 2 passes cover 16 rows.
    unsigned int ar0 = tid >> 4; // 0..7
    unsigned int aq = tid & 15u; // 0..15 -> 16B chunk
    const unsigned char* a_ptr0 = wc_base + (size_t)ar0 * code_row_stride + aq * 16u;
    const unsigned char* a_ptr1 = wc_base + (size_t)(ar0 + 8u) * code_row_stride + aq * 16u;

    // 32 threads = 16 rows x 2 contiguous 16B chunks (32 scale bytes/row).
    unsigned int as_r = tid >> 1; // 0..15 for tid < 32
    unsigned int as_h = tid & 1u; // 0..1
    const unsigned char* as_ptr = (tid < 32u) ? (ws_base + (size_t)as_r * scale_row_stride + as_h * 16u) : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 256u;
        size_t soff = (size_t)kt * 32u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[ar0][aq * 4u], a_ptr0 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[ar0 + 8u][aq * 4u], a_ptr1 + coff, true);
        if (tid < 32u) {
            mg_cp_async_16(&smem.st[st_idx].a_scales[as_r][as_h * 4u], as_ptr + soff, true);
        }
        mg_cp_async_commit();
    };

    const unsigned int* ac_base = reinterpret_cast<const unsigned int*>(act_codes);
    const unsigned int* as_base = reinterpret_cast<const unsigned int*>(act_scales);
    unsigned int bn0 = g;
    unsigned int bn1 = 8u + g;
    bool live0 = bn0 < batch;
    bool live1 = (n_tiles > 1u) && (bn1 < batch);
    const unsigned int* ac0_p0 = ac_base + (size_t)(live0 ? bn0 : 0u) * code_u32_stride + t;
    const unsigned int* ac1_p0 = ac_base + (size_t)(live1 ? bn1 : 0u) * code_u32_stride + t;
    const unsigned int* as0_p0 = as_base + (size_t)(live0 ? bn0 : 0u) * scale_u32_stride;
    const unsigned int* as1_p0 = as_base + (size_t)(live1 ? bn1 : 0u) * scale_u32_stride;

    float d_hi[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d_lo[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    unsigned int k_tiles = cols >> 9; // cols / 512
    load_stage(0u, 0u);
    if (k_tiles > 1u) load_stage(1u, 1u);

    for (unsigned int kt = 0u; kt < k_tiles; ++kt) {
        unsigned int cur = kt % 3u;
        if (kt + 2u < k_tiles) {
            load_stage((kt + 2u) % 3u, kt + 2u);
            mg_cp_async_wait<2>();
        } else if (kt + 1u < k_tiles) {
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (unsigned int ks = 0u; ks < 2u; ++ks) {
            unsigned int sub = warp * 2u + ks; // 0..7 within K=512
            unsigned int sm_col = sub * 8u;
            unsigned int a0 = smem.st[cur].a_codes[g][sm_col + t];
            unsigned int a1 = smem.st[cur].a_codes[g + 8u][sm_col + t];
            unsigned int a2 = smem.st[cur].a_codes[g][sm_col + 4u + t];
            unsigned int a3 = smem.st[cur].a_codes[g + 8u][sm_col + 4u + t];
            unsigned int sa = (t == 0u) ? smem.st[cur].a_scales[g][sub]
                            : ((t == 1u) ? smem.st[cur].a_scales[g + 8u][sub] : 0u);

            size_t ku = (size_t)kt * 64u + (size_t)sub * 8u;
            size_t ks_off = (size_t)kt * 8u + (size_t)sub;

            {
                unsigned int b0 = live0 ? __ldg(ac0_p0 + ku) : 0u;
                unsigned int b1 = live0 ? __ldg(ac0_p0 + ku + 4u) : 0u;
                unsigned int sb = (t == 0u && live0) ? __ldg(as0_p0 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], a0, a1, a2, a3, b0, b1, sa, sb);

                unsigned int b0_1 = live0 ? __ldg(ac0_p0 + piece_code_u32 + ku) : 0u;
                unsigned int b1_1 = live0 ? __ldg(ac0_p0 + piece_code_u32 + ku + 4u) : 0u;
                unsigned int sb_1 = (t == 0u && live0) ? __ldg(as0_p0 + piece_scale_u32 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(d_lo[0][0], d_lo[0][1], d_lo[0][2], d_lo[0][3], a0, a1, a2, a3, b0_1, b1_1, sa,
                                      sb_1);

                if constexpr (PIECES == 3) {
                    unsigned int b0_2 = live0 ? __ldg(ac0_p0 + 2u * piece_code_u32 + ku) : 0u;
                    unsigned int b1_2 = live0 ? __ldg(ac0_p0 + 2u * piece_code_u32 + ku + 4u) : 0u;
                    unsigned int sb_2 = (t == 0u && live0) ? __ldg(as0_p0 + 2u * piece_scale_u32 + ks_off) : 0u;
                    mg_mma_nvfp4_m16n8k64(d_lo[0][0], d_lo[0][1], d_lo[0][2], d_lo[0][3], a0, a1, a2, a3, b0_2, b1_2,
                                          sa, sb_2);
                }
            }
            if (n_tiles > 1u) {
                unsigned int c0 = live1 ? __ldg(ac1_p0 + ku) : 0u;
                unsigned int c1 = live1 ? __ldg(ac1_p0 + ku + 4u) : 0u;
                unsigned int cs = (t == 0u && live1) ? __ldg(as1_p0 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], a0, a1, a2, a3, c0, c1, sa, cs);

                unsigned int c0_1 = live1 ? __ldg(ac1_p0 + piece_code_u32 + ku) : 0u;
                unsigned int c1_1 = live1 ? __ldg(ac1_p0 + piece_code_u32 + ku + 4u) : 0u;
                unsigned int cs_1 = (t == 0u && live1) ? __ldg(as1_p0 + piece_scale_u32 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(d_lo[1][0], d_lo[1][1], d_lo[1][2], d_lo[1][3], a0, a1, a2, a3, c0_1, c1_1, sa,
                                      cs_1);

                if constexpr (PIECES == 3) {
                    unsigned int c0_2 = live1 ? __ldg(ac1_p0 + 2u * piece_code_u32 + ku) : 0u;
                    unsigned int c1_2 = live1 ? __ldg(ac1_p0 + 2u * piece_code_u32 + ku + 4u) : 0u;
                    unsigned int cs_2 = (t == 0u && live1) ? __ldg(as1_p0 + 2u * piece_scale_u32 + ks_off) : 0u;
                    mg_mma_nvfp4_m16n8k64(d_lo[1][0], d_lo[1][1], d_lo[1][2], d_lo[1][3], a0, a1, a2, a3, c0_2, c1_2,
                                          sa, cs_2);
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
                smem.red[warp][col0][g] = (d_hi[nt][0] * g0 + d_lo[nt][0] * g1) * scale2;
                smem.red[warp][col0][g + 8u] = (d_hi[nt][2] * g0 + d_lo[nt][2] * g1) * scale2;
            }
            if (col1 < batch) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.red[warp][col1][g] = (d_hi[nt][1] * g0 + d_lo[nt][1] * g1) * scale2;
                smem.red[warp][col1][g + 8u] = (d_hi[nt][3] * g0 + d_lo[nt][3] * g1) * scale2;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void mg_nvfp4_mma_gemm_b16_k128_store(const MgNvfp4GemmB16K512Smem& smem, float* dst,
                                                                 unsigned int dst_row0, unsigned int dst_stride,
                                                                 unsigned int batch) {
    unsigned int tid = threadIdx.x;
    if (tid < 64u) {
        unsigned int ln = tid >> 2;           // 0..15
        unsigned int r_vec = (tid & 3u) * 4u; // 0, 4, 8, 12
        if (ln < batch) {
            float4 v0 = *reinterpret_cast<const float4*>(&smem.red[0][ln][r_vec]);
            float4 v1 = *reinterpret_cast<const float4*>(&smem.red[1][ln][r_vec]);
            float4 v2 = *reinterpret_cast<const float4*>(&smem.red[2][ln][r_vec]);
            float4 v3 = *reinterpret_cast<const float4*>(&smem.red[3][ln][r_vec]);
            float4 out_v = make_float4(v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y,
                                       v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
            *reinterpret_cast<float4*>(dst + (size_t)ln * dst_stride + dst_row0 + r_vec) = out_v;
        }
    }
}

extern "C" __global__ void mg_nvfp4_mma_gemm_b16_k128(const unsigned char* w_codes, const unsigned char* w_scales,
                                                      float scale2, const unsigned char* act_codes,
                                                      const unsigned char* act_scales, const float* act_gscales,
                                                      float* y, unsigned int rows, unsigned int cols,
                                                      unsigned int batch) {
    unsigned int m_tile = blockIdx.x;
    __shared__ alignas(16) MgNvfp4GemmB16K512Smem smem;
    mg_nvfp4_mma_gemm_b16_k128_core<3>(smem, w_codes, w_scales, scale2, act_codes, act_scales, act_gscales, m_tile,
                                       cols, batch);
    mg_nvfp4_mma_gemm_b16_k128_store(smem, y, m_tile * 16u, rows, batch);
}

// Fused decode Q + K + V + attn_gate MMA GEMM for `batch <= 16` over concatenated `[q, k, v, gate]` weights.
// Requires `q_dim % 16 == 0`, `kv_dim % 16 == 0`, `cols % 512 == 0`.
// Grid: ((2 * q_dim + 2 * kv_dim) / 16, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void mg_nvfp4_mma_gemm_b16_k128_qkvg(
    const unsigned char* w_codes, const unsigned char* w_scales, float q_scale2, float k_scale2, float v_scale2,
    float g_scale2, const unsigned char* act_codes, const unsigned char* act_scales, const float* act_gscales,
    float* y_q, float* y_k, float* y_v, float* y_g, unsigned int q_dim, unsigned int kv_dim, unsigned int cols,
    unsigned int batch) {
    unsigned int m_tile = blockIdx.x;
    unsigned int global_row0 = m_tile * 16u;
    float* dst;
    unsigned int dst_row0;
    unsigned int dst_stride;
    float scale2;
    if (global_row0 < q_dim) {
        dst = y_q;
        dst_row0 = global_row0;
        dst_stride = q_dim;
        scale2 = q_scale2;
    } else if (global_row0 < q_dim + kv_dim) {
        dst = y_k;
        dst_row0 = global_row0 - q_dim;
        dst_stride = kv_dim;
        scale2 = k_scale2;
    } else if (global_row0 < q_dim + 2u * kv_dim) {
        dst = y_v;
        dst_row0 = global_row0 - (q_dim + kv_dim);
        dst_stride = kv_dim;
        scale2 = v_scale2;
    } else {
        dst = y_g;
        dst_row0 = global_row0 - (q_dim + 2u * kv_dim);
        dst_stride = q_dim;
        scale2 = g_scale2;
    }
    __shared__ alignas(16) MgNvfp4GemmB16K512Smem smem;
    mg_nvfp4_mma_gemm_b16_k128_core<3>(smem, w_codes, w_scales, scale2, act_codes, act_scales, act_gscales, m_tile,
                                       cols, batch);
    mg_nvfp4_mma_gemm_b16_k128_store(smem, dst, dst_row0, dst_stride, batch);
}

// Fused greedy `lm_head` + softcap + per-CTA argmax for `1 <= batch <= 16`.
// Eliminates writing/reading the full `[batch, vocab]` logits tensor (39 MB -> 1.6 MB DRAM traffic)
// while applying `output_multiplier` and `softcap` identically to the dense path.
// Requires `vocab % 16 == 0`, `cols % 512 == 0`.
// Grid: (vocab / 16, 1, 1), Block: (128, 1, 1). Followed by `mg_argmax_stage2(..., vocab / 16)`.
extern "C" __global__ void mg_nvfp4_mma_gemm_b16_k128_argmax(
    const unsigned char* w_codes, const unsigned char* w_scales, float scale2, const unsigned char* act_codes,
    const unsigned char* act_scales, const float* act_gscales, float* block_vals, unsigned int* block_ids,
    unsigned int vocab, unsigned int cols, unsigned int batch, float out_mult, float softcap) {
    unsigned int m_tile = blockIdx.x;
    __shared__ alignas(16) MgNvfp4GemmB16K512Smem smem;
    mg_nvfp4_mma_gemm_b16_k128_core<3>(smem, w_codes, w_scales, scale2, act_codes, act_scales, act_gscales, m_tile,
                                       cols, batch);

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;   // 0..3
    unsigned int lane = tid & 31u;  // 0..31
    unsigned int half = lane >> 4;  // 0..1
    unsigned int r = lane & 15u;    // 0..15
    unsigned int n_tiles = vocab >> 4;
    unsigned int base_id = m_tile * 16u + r;

#pragma unroll
    for (unsigned int pass = 0u; pass < 2u; ++pass) {
        unsigned int ln = pass * 8u + warp * 2u + half;
        float best_v = -3.402823466e+38f;
        unsigned int best_i = 0xffffffffu;
        if (ln < batch) {
            float v = smem.red[0][ln][r] + smem.red[1][ln][r] + smem.red[2][ln][r] + smem.red[3][ln][r];
            v *= out_mult;
            if (softcap > 0.0f) {
                v = softcap * tanhf(v / softcap);
            }
            best_v = v;
            best_i = base_id;
        }
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
            unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (ln < batch && r == 0u) {
            size_t out_off = (size_t)ln * n_tiles + m_tile;
            block_vals[out_off] = best_v;
            block_ids[out_off] = best_i;
        }
    }
}

// High-bandwidth 32-row/CTA (2 M-tiles/CTA, K_TILE = 512) 3-stage cp.async NVFP4 MMA GEMM for
// `1 <= batch <= 16`. Reuses every L1/L2 `__ldg` activation read across 2 M-tiles (matching
// `mg_nvfp4_mma_gate_up_b16_k128`'s 29.1 KB smem / ~209 GB/s layout) to cut activation L1/L2
// pressure in half vs 16-row/CTA.
// Requires `rows % 32 == 0`, `cols % 512 == 0`, `1 <= batch <= 16`.
struct MgNvfp4GemmB16K512M32Stage {
    unsigned int a_codes[2][16][68];
    unsigned int a_scales[2][16][8];
};
union MgNvfp4GemmB16K512M32Smem {
    MgNvfp4GemmB16K512M32Stage st[3]; // 3-stage cp.async pipeline (29.1 KB smem)
    float red[2][4][16][20];          // [half 0..1][warp 0..3][batch 0..15][row 0..15 + 4 pad] = 10.2 KB
};

template <int PIECES>
__device__ __forceinline__ void mg_nvfp4_mma_gemm_b16_k128_m32_core_range(
    MgNvfp4GemmB16K512M32Smem& smem, const unsigned char* w_codes, const unsigned char* w_scales, float scale2,
    const unsigned char* act_codes, const unsigned char* act_scales, const float* act_gscales, unsigned int m_tile,
    unsigned int cols, unsigned int batch, unsigned int kt_start, unsigned int kt_end) {
    unsigned int n_tiles = (batch + 7u) >> 3;
    __shared__ float s_g0[16];
    __shared__ float s_g1[16];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5; // 0..3 (split-K slice of 128 elements each)
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 16u) {
        bool live = tid < batch;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tid] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tid + 1u] : 0.0f;
    }

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t code_u32_stride = cols >> 3;
    size_t scale_u32_stride = cols >> 6;
    size_t piece_code_u32 = (size_t)batch * code_u32_stride;
    size_t piece_scale_u32 = (size_t)batch * scale_u32_stride;

    const unsigned char* wc_lo = w_codes + (size_t)(m_tile * 32u) * code_row_stride;
    const unsigned char* ws_lo = w_scales + (size_t)(m_tile * 32u) * scale_row_stride;
    const unsigned char* wc_hi = wc_lo + (size_t)16u * code_row_stride;
    const unsigned char* ws_hi = ws_lo + (size_t)16u * scale_row_stride;

    unsigned int ar0 = tid >> 4; // 0..7
    unsigned int aq = tid & 15u; // 0..15
    const unsigned char* a0_ptr0 = wc_lo + (size_t)ar0 * code_row_stride + aq * 16u;
    const unsigned char* a0_ptr1 = wc_lo + (size_t)(ar0 + 8u) * code_row_stride + aq * 16u;
    const unsigned char* a1_ptr0 = wc_hi + (size_t)ar0 * code_row_stride + aq * 16u;
    const unsigned char* a1_ptr1 = wc_hi + (size_t)(ar0 + 8u) * code_row_stride + aq * 16u;

    unsigned int as_m = tid >> 5;         // 0 = lo, 1 = hi (for tid < 64)
    unsigned int as_r = (tid >> 1) & 15u; // 0..15
    unsigned int as_h = tid & 1u;         // 0..1
    const unsigned char* as_ptr =
        (tid < 64u) ? (((as_m == 0u) ? ws_lo : ws_hi) + (size_t)as_r * scale_row_stride + as_h * 16u) : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 256u;
        size_t soff = (size_t)kt * 32u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[0][ar0][aq * 4u], a0_ptr0 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[0][ar0 + 8u][aq * 4u], a0_ptr1 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[1][ar0][aq * 4u], a1_ptr0 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[1][ar0 + 8u][aq * 4u], a1_ptr1 + coff, true);
        if (tid < 64u) {
            mg_cp_async_16(&smem.st[st_idx].a_scales[as_m][as_r][as_h * 4u], as_ptr + soff, true);
        }
        mg_cp_async_commit();
    };

    const unsigned int* ac_base = reinterpret_cast<const unsigned int*>(act_codes);
    const unsigned int* as_base = reinterpret_cast<const unsigned int*>(act_scales);
    unsigned int bn0 = g;
    unsigned int bn1 = 8u + g;
    bool live0 = bn0 < batch;
    bool live1 = (n_tiles > 1u) && (bn1 < batch);
    const unsigned int* ac0_p0 = ac_base + (size_t)(live0 ? bn0 : 0u) * code_u32_stride + t;
    const unsigned int* ac1_p0 = ac_base + (size_t)(live1 ? bn1 : 0u) * code_u32_stride + t;
    const unsigned int* as0_p0 = as_base + (size_t)(live0 ? bn0 : 0u) * scale_u32_stride;
    const unsigned int* as1_p0 = as_base + (size_t)(live1 ? bn1 : 0u) * scale_u32_stride;

    float d0_hi[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d0_lo[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d1_hi[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float d1_lo[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    unsigned int n_kt = (kt_end > kt_start) ? (kt_end - kt_start) : 0u;
    if (n_kt > 0u) load_stage(0u, kt_start);
    if (n_kt > 1u) load_stage(1u, kt_start + 1u);

    for (unsigned int step = 0u; step < n_kt; ++step) {
        unsigned int kt = kt_start + step;
        unsigned int cur = step % 3u;
        if (step + 2u < n_kt) {
            load_stage((step + 2u) % 3u, kt + 2u);
            mg_cp_async_wait<2>();
        } else if (step + 1u < n_kt) {
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (unsigned int ks = 0u; ks < 2u; ++ks) {
            unsigned int sub = warp * 2u + ks;
            unsigned int sm_col = sub * 8u;
            unsigned int a00 = smem.st[cur].a_codes[0][g][sm_col + t];
            unsigned int a01 = smem.st[cur].a_codes[0][g + 8u][sm_col + t];
            unsigned int a02 = smem.st[cur].a_codes[0][g][sm_col + 4u + t];
            unsigned int a03 = smem.st[cur].a_codes[0][g + 8u][sm_col + 4u + t];
            unsigned int sa0 = (t == 0u) ? smem.st[cur].a_scales[0][g][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[0][g + 8u][sub] : 0u);

            unsigned int a10 = smem.st[cur].a_codes[1][g][sm_col + t];
            unsigned int a11 = smem.st[cur].a_codes[1][g + 8u][sm_col + t];
            unsigned int a12 = smem.st[cur].a_codes[1][g][sm_col + 4u + t];
            unsigned int a13 = smem.st[cur].a_codes[1][g + 8u][sm_col + 4u + t];
            unsigned int sa1 = (t == 0u) ? smem.st[cur].a_scales[1][g][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[1][g + 8u][sub] : 0u);

            size_t ku = (size_t)kt * 64u + (size_t)sub * 8u;
            size_t ks_off = (size_t)kt * 8u + (size_t)sub;

            {
                unsigned int b0 = live0 ? __ldg(ac0_p0 + ku) : 0u;
                unsigned int b1 = live0 ? __ldg(ac0_p0 + ku + 4u) : 0u;
                unsigned int sb = (t == 0u && live0) ? __ldg(as0_p0 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(d0_hi[0][0], d0_hi[0][1], d0_hi[0][2], d0_hi[0][3], a00, a01, a02, a03, b0, b1,
                                      sa0, sb);
                mg_mma_nvfp4_m16n8k64(d1_hi[0][0], d1_hi[0][1], d1_hi[0][2], d1_hi[0][3], a10, a11, a12, a13, b0, b1,
                                      sa1, sb);

                unsigned int b0_1 = live0 ? __ldg(ac0_p0 + piece_code_u32 + ku) : 0u;
                unsigned int b1_1 = live0 ? __ldg(ac0_p0 + piece_code_u32 + ku + 4u) : 0u;
                unsigned int sb_1 = (t == 0u && live0) ? __ldg(as0_p0 + piece_scale_u32 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(d0_lo[0][0], d0_lo[0][1], d0_lo[0][2], d0_lo[0][3], a00, a01, a02, a03, b0_1,
                                      b1_1, sa0, sb_1);
                mg_mma_nvfp4_m16n8k64(d1_lo[0][0], d1_lo[0][1], d1_lo[0][2], d1_lo[0][3], a10, a11, a12, a13, b0_1,
                                      b1_1, sa1, sb_1);

                if constexpr (PIECES == 3) {
                    unsigned int b0_2 = live0 ? __ldg(ac0_p0 + 2u * piece_code_u32 + ku) : 0u;
                    unsigned int b1_2 = live0 ? __ldg(ac0_p0 + 2u * piece_code_u32 + ku + 4u) : 0u;
                    unsigned int sb_2 = (t == 0u && live0) ? __ldg(as0_p0 + 2u * piece_scale_u32 + ks_off) : 0u;
                    mg_mma_nvfp4_m16n8k64(d0_lo[0][0], d0_lo[0][1], d0_lo[0][2], d0_lo[0][3], a00, a01, a02, a03, b0_2,
                                          b1_2, sa0, sb_2);
                    mg_mma_nvfp4_m16n8k64(d1_lo[0][0], d1_lo[0][1], d1_lo[0][2], d1_lo[0][3], a10, a11, a12, a13, b0_2,
                                          b1_2, sa1, sb_2);
                }
            }
            if (n_tiles > 1u) {
                unsigned int c0 = live1 ? __ldg(ac1_p0 + ku) : 0u;
                unsigned int c1 = live1 ? __ldg(ac1_p0 + ku + 4u) : 0u;
                unsigned int cs = (t == 0u && live1) ? __ldg(as1_p0 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(d0_hi[1][0], d0_hi[1][1], d0_hi[1][2], d0_hi[1][3], a00, a01, a02, a03, c0, c1,
                                      sa0, cs);
                mg_mma_nvfp4_m16n8k64(d1_hi[1][0], d1_hi[1][1], d1_hi[1][2], d1_hi[1][3], a10, a11, a12, a13, c0, c1,
                                      sa1, cs);

                unsigned int c0_1 = live1 ? __ldg(ac1_p0 + piece_code_u32 + ku) : 0u;
                unsigned int c1_1 = live1 ? __ldg(ac1_p0 + piece_code_u32 + ku + 4u) : 0u;
                unsigned int cs_1 = (t == 0u && live1) ? __ldg(as1_p0 + piece_scale_u32 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(d0_lo[1][0], d0_lo[1][1], d0_lo[1][2], d0_lo[1][3], a00, a01, a02, a03, c0_1,
                                      c1_1, sa0, cs_1);
                mg_mma_nvfp4_m16n8k64(d1_lo[1][0], d1_lo[1][1], d1_lo[1][2], d1_lo[1][3], a10, a11, a12, a13, c0_1,
                                      c1_1, sa1, cs_1);

                if constexpr (PIECES == 3) {
                    unsigned int c0_2 = live1 ? __ldg(ac1_p0 + 2u * piece_code_u32 + ku) : 0u;
                    unsigned int c1_2 = live1 ? __ldg(ac1_p0 + 2u * piece_code_u32 + ku + 4u) : 0u;
                    unsigned int cs_2 = (t == 0u && live1) ? __ldg(as1_p0 + 2u * piece_scale_u32 + ks_off) : 0u;
                    mg_mma_nvfp4_m16n8k64(d0_lo[1][0], d0_lo[1][1], d0_lo[1][2], d0_lo[1][3], a00, a01, a02, a03, c0_2,
                                          c1_2, sa0, cs_2);
                    mg_mma_nvfp4_m16n8k64(d1_lo[1][0], d1_lo[1][1], d1_lo[1][2], d1_lo[1][3], a10, a11, a12, a13, c0_2,
                                          c1_2, sa1, cs_2);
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
                smem.red[0][warp][col0][g] = (d0_hi[nt][0] * g0 + d0_lo[nt][0] * g1) * scale2;
                smem.red[0][warp][col0][g + 8u] = (d0_hi[nt][2] * g0 + d0_lo[nt][2] * g1) * scale2;
                smem.red[1][warp][col0][g] = (d1_hi[nt][0] * g0 + d1_lo[nt][0] * g1) * scale2;
                smem.red[1][warp][col0][g + 8u] = (d1_hi[nt][2] * g0 + d1_lo[nt][2] * g1) * scale2;
            }
            if (col1 < batch) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.red[0][warp][col1][g] = (d0_hi[nt][1] * g0 + d0_lo[nt][1] * g1) * scale2;
                smem.red[0][warp][col1][g + 8u] = (d0_hi[nt][3] * g0 + d0_lo[nt][3] * g1) * scale2;
                smem.red[1][warp][col1][g] = (d1_hi[nt][1] * g0 + d1_lo[nt][1] * g1) * scale2;
                smem.red[1][warp][col1][g + 8u] = (d1_hi[nt][3] * g0 + d1_lo[nt][3] * g1) * scale2;
            }
        }
    }
    __syncthreads();
}

template <int PIECES>
__device__ __forceinline__ void mg_nvfp4_mma_gemm_b16_k128_m32_core(
    MgNvfp4GemmB16K512M32Smem& smem, const unsigned char* w_codes, const unsigned char* w_scales, float scale2,
    const unsigned char* act_codes, const unsigned char* act_scales, const float* act_gscales, unsigned int m_tile,
    unsigned int cols, unsigned int batch) {
    mg_nvfp4_mma_gemm_b16_k128_m32_core_range<PIECES>(smem, w_codes, w_scales, scale2, act_codes, act_scales,
                                                      act_gscales, m_tile, cols, batch, 0u, cols >> 9);
}

__device__ __forceinline__ void mg_nvfp4_mma_gemm_b16_k128_m32_store(const MgNvfp4GemmB16K512M32Smem& smem, float* dst,
                                                                     unsigned int dst_row0, unsigned int dst_stride,
                                                                     unsigned int batch) {
    unsigned int tid = threadIdx.x;
    unsigned int half = tid >> 6;          // 0 or 1
    unsigned int ln = (tid >> 2) & 15u;    // 0..15
    unsigned int r_vec = (tid & 3u) * 4u;  // 0, 4, 8, 12
    if (ln < batch) {
        float4 v0 = *reinterpret_cast<const float4*>(&smem.red[half][0][ln][r_vec]);
        float4 v1 = *reinterpret_cast<const float4*>(&smem.red[half][1][ln][r_vec]);
        float4 v2 = *reinterpret_cast<const float4*>(&smem.red[half][2][ln][r_vec]);
        float4 v3 = *reinterpret_cast<const float4*>(&smem.red[half][3][ln][r_vec]);
        float4 out_v = make_float4(v0.x + v1.x + v2.x + v3.x, v0.y + v1.y + v2.y + v3.y,
                                   v0.z + v1.z + v2.z + v3.z, v0.w + v1.w + v2.w + v3.w);
        *reinterpret_cast<float4*>(dst + (size_t)ln * dst_stride + dst_row0 + half * 16u + r_vec) = out_v;
    }
}

// Grid: (rows / 32, 1, 1), Block: (128, 1, 1). Requires `rows % 32 == 0`, `cols % 512 == 0`, `1 <= batch <= 16`.
extern "C" __global__ void mg_nvfp4_mma_gemm_b16_k128_m32(const unsigned char* w_codes, const unsigned char* w_scales,
                                                          float scale2, const unsigned char* act_codes,
                                                          const unsigned char* act_scales, const float* act_gscales,
                                                          float* y, unsigned int rows, unsigned int cols,
                                                          unsigned int batch) {
    unsigned int m_tile = blockIdx.x;
    __shared__ alignas(16) MgNvfp4GemmB16K512M32Smem smem;
    mg_nvfp4_mma_gemm_b16_k128_m32_core<3>(smem, w_codes, w_scales, scale2, act_codes, act_scales, act_gscales, m_tile,
                                           cols, batch);
    mg_nvfp4_mma_gemm_b16_k128_m32_store(smem, y, m_tile * 32u, rows, batch);
}

// Cross-CTA split-K variant of `mg_nvfp4_mma_gemm_b16_k128_m32` to eliminate tail-wave SM starvation
// on small-grid decode projections (`o_proj`, `mlp_down_proj`, draft `q/k/v`).
// Grid: (rows / 32, split_k, 1), Block: (128, 1, 1). Followed by `mg_splitk_reduce`.
extern "C" __global__ void mg_nvfp4_mma_gemm_b16_k128_m32_splitk(const unsigned char* w_codes,
                                                                 const unsigned char* w_scales, float scale2,
                                                                 const unsigned char* act_codes,
                                                                 const unsigned char* act_scales,
                                                                 const float* act_gscales, float* partial,
                                                                 unsigned int rows, unsigned int cols,
                                                                 unsigned int batch, unsigned int split_k) {
    unsigned int m_tile = blockIdx.x;
    unsigned int split_id = blockIdx.y;
    unsigned int k_tiles_total = cols >> 9;
    unsigned int kt_per = (k_tiles_total + split_k - 1u) / split_k;
    unsigned int kt_start = split_id * kt_per;
    unsigned int kt_end = kt_start + kt_per;
    if (kt_end > k_tiles_total) kt_end = k_tiles_total;
    __shared__ alignas(16) MgNvfp4GemmB16K512M32Smem smem;
    mg_nvfp4_mma_gemm_b16_k128_m32_core_range<3>(smem, w_codes, w_scales, scale2, act_codes, act_scales, act_gscales,
                                                 m_tile, cols, batch, kt_start, kt_end);
    float* dst = partial + (size_t)split_id * batch * rows;
    mg_nvfp4_mma_gemm_b16_k128_m32_store(smem, dst, m_tile * 32u, rows, batch);
}

// Deterministic vectorized `float4` reduction of `split_k` partial outputs `[split_k, n]` -> `y[n]`.
// Requires `n % 4 == 0`. Grid: (ceil((n / 4) / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_splitk_reduce(const float* __restrict__ partial, float* __restrict__ y, unsigned int n,
                                            unsigned int split_k) {
    unsigned int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int n4 = n >> 2;
    if (idx4 >= n4) return;
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    float4 acc = p4[idx4];
    for (unsigned int s = 1u; s < split_k; ++s) {
        float4 v = p4[(size_t)s * n4 + idx4];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    reinterpret_cast<float4*>(y)[idx4] = acc;
}

// Fused 32-row/CTA Q + K + V + attn_gate MMA GEMM for `batch <= 16`.
// Requires `q_dim % 32 == 0`, `kv_dim % 32 == 0`, `cols % 512 == 0`.
// Grid: ((2 * q_dim + 2 * kv_dim) / 32, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void mg_nvfp4_mma_gemm_b16_k128_qkvg_m32(
    const unsigned char* w_codes, const unsigned char* w_scales, float q_scale2, float k_scale2, float v_scale2,
    float g_scale2, const unsigned char* act_codes, const unsigned char* act_scales, const float* act_gscales,
    float* y_q, float* y_k, float* y_v, float* y_g, unsigned int q_dim, unsigned int kv_dim, unsigned int cols,
    unsigned int batch) {
    unsigned int m_tile = blockIdx.x;
    unsigned int global_row0 = m_tile * 32u;
    float* dst;
    unsigned int dst_row0;
    unsigned int dst_stride;
    float scale2;
    if (global_row0 < q_dim) {
        dst = y_q;
        dst_row0 = global_row0;
        dst_stride = q_dim;
        scale2 = q_scale2;
    } else if (global_row0 < q_dim + kv_dim) {
        dst = y_k;
        dst_row0 = global_row0 - q_dim;
        dst_stride = kv_dim;
        scale2 = k_scale2;
    } else if (global_row0 < q_dim + 2u * kv_dim) {
        dst = y_v;
        dst_row0 = global_row0 - (q_dim + kv_dim);
        dst_stride = kv_dim;
        scale2 = v_scale2;
    } else {
        dst = y_g;
        dst_row0 = global_row0 - (q_dim + 2u * kv_dim);
        dst_stride = q_dim;
        scale2 = g_scale2;
    }
    __shared__ alignas(16) MgNvfp4GemmB16K512M32Smem smem;
    mg_nvfp4_mma_gemm_b16_k128_m32_core<3>(smem, w_codes, w_scales, scale2, act_codes, act_scales, act_gscales, m_tile,
                                           cols, batch);
    mg_nvfp4_mma_gemm_b16_k128_m32_store(smem, dst, dst_row0, dst_stride, batch);
}

// Fused 32-row/CTA `lm_head` + `output_multiplier` + optional tanh softcap for `1 <= batch <= 16`.
// Eliminates the separate `mg_scale_softcap_batch` DRAM round-trip for `verify_batch_topk`,
// `verify_batch_logits`, and `draft_step`.
// Grid: (vocab / 32, 1, 1), Block: (128, 1, 1). Requires `vocab % 32 == 0`, `cols % 512 == 0`.
extern "C" __global__ void mg_nvfp4_mma_gemm_b16_k128_softcap_m32(
    const unsigned char* w_codes, const unsigned char* w_scales, float scale2, const unsigned char* act_codes,
    const unsigned char* act_scales, const float* act_gscales, float* logits, unsigned int vocab, unsigned int cols,
    unsigned int batch, float out_mult, float softcap) {
    unsigned int m_tile = blockIdx.x;
    __shared__ alignas(16) MgNvfp4GemmB16K512M32Smem smem;
    mg_nvfp4_mma_gemm_b16_k128_m32_core<3>(smem, w_codes, w_scales, scale2, act_codes, act_scales, act_gscales, m_tile,
                                           cols, batch);
    unsigned int tid = threadIdx.x;
    unsigned int half = tid >> 6;
    unsigned int ln = (tid >> 2) & 15u;
    unsigned int r_vec = (tid & 3u) * 4u;
    if (ln < batch) {
        float4 v0 = *reinterpret_cast<const float4*>(&smem.red[half][0][ln][r_vec]);
        float4 v1 = *reinterpret_cast<const float4*>(&smem.red[half][1][ln][r_vec]);
        float4 v2 = *reinterpret_cast<const float4*>(&smem.red[half][2][ln][r_vec]);
        float4 v3 = *reinterpret_cast<const float4*>(&smem.red[half][3][ln][r_vec]);
        auto sc = [&](float x) -> float {
            float v = x * out_mult;
            return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
        };
        float4 out_v = make_float4(sc(v0.x + v1.x + v2.x + v3.x), sc(v0.y + v1.y + v2.y + v3.y),
                                   sc(v0.z + v1.z + v2.z + v3.z), sc(v0.w + v1.w + v2.w + v3.w));
        *reinterpret_cast<float4*>(logits + (size_t)ln * vocab + m_tile * 32u + half * 16u + r_vec) = out_v;
    }
}

// Fused 32-row/CTA greedy `lm_head` + softcap + per-CTA argmax for `1 <= batch <= 16`.
// Grid: (vocab / 32, 1, 1), Block: (128, 1, 1). Followed by `mg_argmax_stage2(..., vocab / 32)`.
extern "C" __global__ void mg_nvfp4_mma_gemm_b16_k128_argmax_m32(
    const unsigned char* w_codes, const unsigned char* w_scales, float scale2, const unsigned char* act_codes,
    const unsigned char* act_scales, const float* act_gscales, float* block_vals, unsigned int* block_ids,
    unsigned int vocab, unsigned int cols, unsigned int batch, float out_mult, float softcap) {
    unsigned int m_tile = blockIdx.x;
    __shared__ alignas(16) MgNvfp4GemmB16K512M32Smem smem;
    mg_nvfp4_mma_gemm_b16_k128_m32_core<3>(smem, w_codes, w_scales, scale2, act_codes, act_scales, act_gscales, m_tile,
                                           cols, batch);

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;  // 0..3
    unsigned int lane = tid & 31u; // 0..31 covers all 32 rows of this CTA
    unsigned int half = lane >> 4; // 0 or 1
    unsigned int r = lane & 15u;   // 0..15
    unsigned int n_tiles = vocab >> 5;
    unsigned int base_id = m_tile * 32u + lane;

    for (unsigned int pass = 0u; pass < 4u; ++pass) {
        unsigned int ln = pass * 4u + warp;
        float best_v = -3.402823466e+38f;
        unsigned int best_i = 0xffffffffu;
        if (ln < batch) {
            float v = smem.red[half][0][ln][r] + smem.red[half][1][ln][r] + smem.red[half][2][ln][r] +
                      smem.red[half][3][ln][r];
            v *= out_mult;
            if (softcap > 0.0f) {
                v = softcap * tanhf(v / softcap);
            }
            best_v = v;
            best_i = base_id;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
            unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (ln < batch && lane == 0u) {
            size_t out_off = (size_t)ln * n_tiles + m_tile;
            block_vals[out_off] = best_v;
            block_ids[out_off] = best_i;
        }
    }
}

// High-bandwidth 256-byte-burst (K_TILE = 512) 2-stage cp.async fused gate + up + SwiGLU for `batch <= 16`.
// Each 128-thread CTA (4 split-K warps) computes 16 output rows of BOTH gate and up, loading
// 256 contiguous weight bytes/row via `cp.async.cg` and reusing L1/L2 activation reads across both.
// Total smem is 19.4 KB (half of previous 36.6 KB).
// Requires `inter % 16 == 0`, `cols % 512 == 0`, `1 <= batch <= 16`.
// Grid: (inter / 16, 1, 1), Block: (128, 1, 1).
struct MgNvfp4GateUpB16K512Stage {
    unsigned int a_codes[2][16][68];
    unsigned int a_scales[2][16][8];
};
union MgNvfp4GateUpB16K512Smem {
    MgNvfp4GateUpB16K512Stage st[3]; // 3-stage cp.async pipeline (29.1 KB smem)
    float red[2][4][16][20]; // [gate/up][warp][batch][row] = 10.2 KB
};

template <int PIECES>
__device__ __forceinline__ void mg_nvfp4_mma_gate_up_b16_k128_impl(
    const unsigned char* gate_codes, const unsigned char* gate_scales, float gate_scale2, const unsigned char* up_codes,
    const unsigned char* up_scales, float up_scale2, const unsigned char* act_codes, const unsigned char* act_scales,
    const float* act_gscales, float* gated, unsigned int inter, unsigned int cols, unsigned int batch) {
    unsigned int m_tile = blockIdx.x; // 16 rows per CTA
    unsigned int n_tiles = (batch + 7u) >> 3;

    __shared__ alignas(16) MgNvfp4GateUpB16K512Smem smem;
    __shared__ float s_g0[16];
    __shared__ float s_g1[16];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5; // 0..3 (split-K slice)
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    if (tid < 16u) {
        bool live = tid < batch;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tid] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tid + 1u] : 0.0f;
    }

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t code_u32_stride = cols >> 3;
    size_t scale_u32_stride = cols >> 6;
    size_t piece_code_u32 = (size_t)batch * code_u32_stride;
    size_t piece_scale_u32 = (size_t)batch * scale_u32_stride;

    const unsigned char* gc_base = gate_codes + (size_t)(m_tile * 16u) * code_row_stride;
    const unsigned char* gs_base = gate_scales + (size_t)(m_tile * 16u) * scale_row_stride;
    const unsigned char* uc_base = up_codes + (size_t)(m_tile * 16u) * code_row_stride;
    const unsigned char* us_base = up_scales + (size_t)(m_tile * 16u) * scale_row_stride;

    unsigned int ar0 = tid >> 4;
    unsigned int aq = tid & 15u;
    const unsigned char* g_ptr0 = gc_base + (size_t)ar0 * code_row_stride + aq * 16u;
    const unsigned char* g_ptr1 = gc_base + (size_t)(ar0 + 8u) * code_row_stride + aq * 16u;
    const unsigned char* u_ptr0 = uc_base + (size_t)ar0 * code_row_stride + aq * 16u;
    const unsigned char* u_ptr1 = uc_base + (size_t)(ar0 + 8u) * code_row_stride + aq * 16u;

    // 64 threads = 2 matrices (gate, up) x 16 rows x 2 contiguous 16B chunks (32 scale bytes/row).
    unsigned int as_m = tid >> 5;       // 0 = gate, 1 = up (for tid < 64)
    unsigned int as_r = (tid >> 1) & 15u;
    unsigned int as_h = tid & 1u;
    const unsigned char* as_ptr =
        (tid < 64u) ? (((as_m == 0u) ? gs_base : us_base) + (size_t)as_r * scale_row_stride + as_h * 16u) : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 256u;
        size_t soff = (size_t)kt * 32u;
        mg_cp_async_16(&smem.st[st_idx].a_codes[0][ar0][aq * 4u], g_ptr0 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[0][ar0 + 8u][aq * 4u], g_ptr1 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[1][ar0][aq * 4u], u_ptr0 + coff, true);
        mg_cp_async_16(&smem.st[st_idx].a_codes[1][ar0 + 8u][aq * 4u], u_ptr1 + coff, true);
        if (tid < 64u) {
            mg_cp_async_16(&smem.st[st_idx].a_scales[as_m][as_r][as_h * 4u], as_ptr + soff, true);
        }
        mg_cp_async_commit();
    };

    const unsigned int* ac_base = reinterpret_cast<const unsigned int*>(act_codes);
    const unsigned int* as_base = reinterpret_cast<const unsigned int*>(act_scales);
    unsigned int bn0 = g;
    unsigned int bn1 = 8u + g;
    bool live0 = bn0 < batch;
    bool live1 = (n_tiles > 1u) && (bn1 < batch);
    const unsigned int* ac0_p0 = ac_base + (size_t)(live0 ? bn0 : 0u) * code_u32_stride + t;
    const unsigned int* ac1_p0 = ac_base + (size_t)(live1 ? bn1 : 0u) * code_u32_stride + t;
    const unsigned int* as0_p0 = as_base + (size_t)(live0 ? bn0 : 0u) * scale_u32_stride;
    const unsigned int* as1_p0 = as_base + (size_t)(live1 ? bn1 : 0u) * scale_u32_stride;

    float dg_hi[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float dg_lo[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float du_hi[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float du_lo[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    unsigned int k_tiles = cols >> 9;
    load_stage(0u, 0u);
    if (k_tiles > 1u) load_stage(1u, 1u);

    for (unsigned int kt = 0u; kt < k_tiles; ++kt) {
        unsigned int cur = kt % 3u;
        if (kt + 2u < k_tiles) {
            load_stage((kt + 2u) % 3u, kt + 2u);
            mg_cp_async_wait<2>();
        } else if (kt + 1u < k_tiles) {
            mg_cp_async_wait<1>();
        } else {
            mg_cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (unsigned int ks = 0u; ks < 2u; ++ks) {
            unsigned int sub = warp * 2u + ks;
            unsigned int sm_col = sub * 8u;
            unsigned int ga0 = smem.st[cur].a_codes[0][g][sm_col + t];
            unsigned int ga1 = smem.st[cur].a_codes[0][g + 8u][sm_col + t];
            unsigned int ga2 = smem.st[cur].a_codes[0][g][sm_col + 4u + t];
            unsigned int ga3 = smem.st[cur].a_codes[0][g + 8u][sm_col + 4u + t];
            unsigned int gsa = (t == 0u) ? smem.st[cur].a_scales[0][g][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[0][g + 8u][sub] : 0u);

            unsigned int ua0 = smem.st[cur].a_codes[1][g][sm_col + t];
            unsigned int ua1 = smem.st[cur].a_codes[1][g + 8u][sm_col + t];
            unsigned int ua2 = smem.st[cur].a_codes[1][g][sm_col + 4u + t];
            unsigned int ua3 = smem.st[cur].a_codes[1][g + 8u][sm_col + 4u + t];
            unsigned int usa = (t == 0u) ? smem.st[cur].a_scales[1][g][sub]
                             : ((t == 1u) ? smem.st[cur].a_scales[1][g + 8u][sub] : 0u);

            size_t ku = (size_t)kt * 64u + (size_t)sub * 8u;
            size_t ks_off = (size_t)kt * 8u + (size_t)sub;

            {
                unsigned int b0 = live0 ? __ldg(ac0_p0 + ku) : 0u;
                unsigned int b1 = live0 ? __ldg(ac0_p0 + ku + 4u) : 0u;
                unsigned int sb = (t == 0u && live0) ? __ldg(as0_p0 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(dg_hi[0][0], dg_hi[0][1], dg_hi[0][2], dg_hi[0][3], ga0, ga1, ga2, ga3, b0, b1,
                                      gsa, sb);
                mg_mma_nvfp4_m16n8k64(du_hi[0][0], du_hi[0][1], du_hi[0][2], du_hi[0][3], ua0, ua1, ua2, ua3, b0, b1,
                                      usa, sb);

                unsigned int b0_1 = live0 ? __ldg(ac0_p0 + piece_code_u32 + ku) : 0u;
                unsigned int b1_1 = live0 ? __ldg(ac0_p0 + piece_code_u32 + ku + 4u) : 0u;
                unsigned int sb_1 = (t == 0u && live0) ? __ldg(as0_p0 + piece_scale_u32 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(dg_lo[0][0], dg_lo[0][1], dg_lo[0][2], dg_lo[0][3], ga0, ga1, ga2, ga3, b0_1,
                                      b1_1, gsa, sb_1);
                mg_mma_nvfp4_m16n8k64(du_lo[0][0], du_lo[0][1], du_lo[0][2], du_lo[0][3], ua0, ua1, ua2, ua3, b0_1,
                                      b1_1, usa, sb_1);

                if constexpr (PIECES == 3) {
                    unsigned int b0_2 = live0 ? __ldg(ac0_p0 + 2u * piece_code_u32 + ku) : 0u;
                    unsigned int b1_2 = live0 ? __ldg(ac0_p0 + 2u * piece_code_u32 + ku + 4u) : 0u;
                    unsigned int sb_2 = (t == 0u && live0) ? __ldg(as0_p0 + 2u * piece_scale_u32 + ks_off) : 0u;
                    mg_mma_nvfp4_m16n8k64(dg_lo[0][0], dg_lo[0][1], dg_lo[0][2], dg_lo[0][3], ga0, ga1, ga2, ga3, b0_2,
                                          b1_2, gsa, sb_2);
                    mg_mma_nvfp4_m16n8k64(du_lo[0][0], du_lo[0][1], du_lo[0][2], du_lo[0][3], ua0, ua1, ua2, ua3, b0_2,
                                          b1_2, usa, sb_2);
                }
            }
            if (n_tiles > 1u) {
                unsigned int c0 = live1 ? __ldg(ac1_p0 + ku) : 0u;
                unsigned int c1 = live1 ? __ldg(ac1_p0 + ku + 4u) : 0u;
                unsigned int cs = (t == 0u && live1) ? __ldg(as1_p0 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(dg_hi[1][0], dg_hi[1][1], dg_hi[1][2], dg_hi[1][3], ga0, ga1, ga2, ga3, c0, c1,
                                      gsa, cs);
                mg_mma_nvfp4_m16n8k64(du_hi[1][0], du_hi[1][1], du_hi[1][2], du_hi[1][3], ua0, ua1, ua2, ua3, c0, c1,
                                      usa, cs);

                unsigned int c0_1 = live1 ? __ldg(ac1_p0 + piece_code_u32 + ku) : 0u;
                unsigned int c1_1 = live1 ? __ldg(ac1_p0 + piece_code_u32 + ku + 4u) : 0u;
                unsigned int cs_1 = (t == 0u && live1) ? __ldg(as1_p0 + piece_scale_u32 + ks_off) : 0u;
                mg_mma_nvfp4_m16n8k64(dg_lo[1][0], dg_lo[1][1], dg_lo[1][2], dg_lo[1][3], ga0, ga1, ga2, ga3, c0_1,
                                      c1_1, gsa, cs_1);
                mg_mma_nvfp4_m16n8k64(du_lo[1][0], du_lo[1][1], du_lo[1][2], du_lo[1][3], ua0, ua1, ua2, ua3, c0_1,
                                      c1_1, usa, cs_1);

                if constexpr (PIECES == 3) {
                    unsigned int c0_2 = live1 ? __ldg(ac1_p0 + 2u * piece_code_u32 + ku) : 0u;
                    unsigned int c1_2 = live1 ? __ldg(ac1_p0 + 2u * piece_code_u32 + ku + 4u) : 0u;
                    unsigned int cs_2 = (t == 0u && live1) ? __ldg(as1_p0 + 2u * piece_scale_u32 + ks_off) : 0u;
                    mg_mma_nvfp4_m16n8k64(dg_lo[1][0], dg_lo[1][1], dg_lo[1][2], dg_lo[1][3], ga0, ga1, ga2, ga3, c0_2,
                                          c1_2, gsa, cs_2);
                    mg_mma_nvfp4_m16n8k64(du_lo[1][0], du_lo[1][1], du_lo[1][2], du_lo[1][3], ua0, ua1, ua2, ua3, c0_2,
                                          c1_2, usa, cs_2);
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
                smem.red[0][warp][col0][g] = (dg_hi[nt][0] * g0 + dg_lo[nt][0] * g1) * gate_scale2;
                smem.red[0][warp][col0][g + 8u] = (dg_hi[nt][2] * g0 + dg_lo[nt][2] * g1) * gate_scale2;
                smem.red[1][warp][col0][g] = (du_hi[nt][0] * g0 + du_lo[nt][0] * g1) * up_scale2;
                smem.red[1][warp][col0][g + 8u] = (du_hi[nt][2] * g0 + du_lo[nt][2] * g1) * up_scale2;
            }
            if (col1 < batch) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.red[0][warp][col1][g] = (dg_hi[nt][1] * g0 + dg_lo[nt][1] * g1) * gate_scale2;
                smem.red[0][warp][col1][g + 8u] = (dg_hi[nt][3] * g0 + dg_lo[nt][3] * g1) * gate_scale2;
                smem.red[1][warp][col1][g] = (du_hi[nt][1] * g0 + du_lo[nt][1] * g1) * up_scale2;
                smem.red[1][warp][col1][g + 8u] = (du_hi[nt][3] * g0 + du_lo[nt][3] * g1) * up_scale2;
            }
        }
    }
    __syncthreads();

    if (tid < 64u) {
        unsigned int ln = tid >> 2;
        unsigned int r_vec = (tid & 3u) * 4u;
        if (ln < batch) {
            float4 g0 = *reinterpret_cast<const float4*>(&smem.red[0][0][ln][r_vec]);
            float4 g1 = *reinterpret_cast<const float4*>(&smem.red[0][1][ln][r_vec]);
            float4 g2 = *reinterpret_cast<const float4*>(&smem.red[0][2][ln][r_vec]);
            float4 g3 = *reinterpret_cast<const float4*>(&smem.red[0][3][ln][r_vec]);
            float4 u0 = *reinterpret_cast<const float4*>(&smem.red[1][0][ln][r_vec]);
            float4 u1 = *reinterpret_cast<const float4*>(&smem.red[1][1][ln][r_vec]);
            float4 u2 = *reinterpret_cast<const float4*>(&smem.red[1][2][ln][r_vec]);
            float4 u3 = *reinterpret_cast<const float4*>(&smem.red[1][3][ln][r_vec]);
            auto sw = [](float gv, float uv) -> float { return (gv / (1.0f + expf(-gv))) * uv; };
            float4 out_v = make_float4(sw(g0.x + g1.x + g2.x + g3.x, u0.x + u1.x + u2.x + u3.x),
                                       sw(g0.y + g1.y + g2.y + g3.y, u0.y + u1.y + u2.y + u3.y),
                                       sw(g0.z + g1.z + g2.z + g3.z, u0.z + u1.z + u2.z + u3.z),
                                       sw(g0.w + g1.w + g2.w + g3.w, u0.w + u1.w + u2.w + u3.w));
            *reinterpret_cast<float4*>(gated + (size_t)ln * inter + m_tile * 16u + r_vec) = out_v;
        }
    }
}

extern "C" __global__ void mg_nvfp4_mma_gate_up_b16_k128(const unsigned char* gate_codes,
                                                         const unsigned char* gate_scales, float gate_scale2,
                                                         const unsigned char* up_codes, const unsigned char* up_scales,
                                                         float up_scale2, const unsigned char* act_codes,
                                                         const unsigned char* act_scales, const float* act_gscales,
                                                         float* gated, unsigned int inter, unsigned int cols,
                                                         unsigned int batch) {
    mg_nvfp4_mma_gate_up_b16_k128_impl<3>(gate_codes, gate_scales, gate_scale2, up_codes, up_scales, up_scale2,
                                          act_codes, act_scales, act_gscales, gated, inter, cols, batch);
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

// Stage 2: Grid (1, batch, 1), Block (256, 1, 1). Reduces `n_blocks` partial winners per row into `out_id[row]`.
extern "C" __global__ void mg_argmax_stage2(const float* block_vals, const unsigned int* block_ids,
                                            unsigned int* out_id, unsigned int n_blocks) {
    __shared__ float s_val[8];
    __shared__ unsigned int s_id[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int row = blockIdx.y;
    size_t base = (size_t)row * n_blocks;
    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0xffffffffu;
    for (unsigned int i = tid; i < n_blocks; i += 256u) {
        float v = block_vals[base + i];
        unsigned int id = block_ids[base + i];
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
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
        out_id[row] = bi;
    }
}

// Deterministic per-row top-k stage 1 over 2048-entry chunks (`k >= 1`, ties break to lowest index,
// NaN mapped to `-INFINITY`). Emits sorted descending top-`k` `(id, val)` pairs per `(slot, block)`.
// Grid: (ceil(vocab / 2048), batch, 1), Block: (256, 1, 1).
#define MG_TOPK_CHUNK 2048u
extern "C" __global__ void mg_topk_stage1(const float* __restrict__ logits, unsigned int* __restrict__ part_ids,
                                          float* __restrict__ part_vals, unsigned int vocab, unsigned int k,
                                          unsigned int blocks_per_row) {
    __shared__ float warp_v[8];
    __shared__ unsigned int warp_i[8];
    __shared__ unsigned int win_idx;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int blk = blockIdx.x;
    unsigned int slot = blockIdx.y;
    unsigned int base = blk * MG_TOPK_CHUNK;
    const float* row = logits + (size_t)slot * vocab;

    float reg_v[8];
    unsigned int reg_i[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned int idx = base + tid + (unsigned int)(r * 256);
        if (idx < vocab) {
            float v = row[idx];
            reg_i[r] = idx;
            reg_v[r] = isnan(v) ? -INFINITY : v;
        } else {
            reg_i[r] = 0xffffffffu;
            reg_v[r] = -INFINITY;
        }
    }

    size_t out_base = ((size_t)slot * blocks_per_row + blk) * k;
    for (unsigned int pass = 0u; pass < k; ++pass) {
        float bv = -INFINITY;
        unsigned int bi = 0xffffffffu;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            unsigned int id = reg_i[r];
            float v = reg_v[r];
            if (id != 0xffffffffu && (v > bv || (v == bv && id < bi))) {
                bv = v;
                bi = id;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            unsigned int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (oi != 0xffffffffu && (bi == 0xffffffffu || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            warp_v[warp] = bv;
            warp_i[warp] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float tv = -INFINITY;
            unsigned int ti = 0xffffffffu;
            for (int w = 0; w < 8; ++w) {
                float ov = warp_v[w];
                unsigned int oi = warp_i[w];
                if (oi != 0xffffffffu && (ti == 0xffffffffu || ov > tv || (ov == tv && oi < ti))) {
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

// O(k) exact k-way pointer merge of `blocks_per_row` (<= 1024, covering vocab up to 2,097,152)
// sorted block lists produced by `mg_topk_stage1`. Works for any `k >= 1` with zero deduplication
// scan and lowest-id tie-breaking.
// Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_topk_stage2(const unsigned int* __restrict__ part_ids,
                                          const float* __restrict__ part_vals, unsigned int* __restrict__ out_ids,
                                          float* __restrict__ out_vals, unsigned int blocks_per_row, unsigned int k) {
    __shared__ float warp_v[8];
    __shared__ unsigned int warp_i[8];
    __shared__ unsigned int warp_b[8];
    __shared__ unsigned int win_blk_sh;

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int slot = blockIdx.x;

    unsigned int cur[4] = {0u, 0u, 0u, 0u};
    float head_v[4];
    unsigned int head_i[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        unsigned int blk = tid + (unsigned int)c * 256u;
        if (blk < blocks_per_row) {
            size_t off = ((size_t)slot * blocks_per_row + blk) * k;
            head_v[c] = part_vals[off];
            head_i[c] = part_ids[off];
        } else {
            head_v[c] = -INFINITY;
            head_i[c] = 0xffffffffu;
        }
    }

    size_t out_base = (size_t)slot * k;
    for (unsigned int pass = 0u; pass < k; ++pass) {
        float bv = -INFINITY;
        unsigned int bi = 0xffffffffu;
        unsigned int bb = 0xffffffffu;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            unsigned int id = head_i[c];
            float v = head_v[c];
            if (id != 0xffffffffu && (bi == 0xffffffffu || v > bv || (v == bv && id < bi))) {
                bv = v;
                bi = id;
                bb = tid + (unsigned int)c * 256u;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            unsigned int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            unsigned int ob = __shfl_xor_sync(0xffffffffu, bb, off);
            if (oi != 0xffffffffu && (bi == 0xffffffffu || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
                bb = ob;
            }
        }
        if (lane == 0u) {
            warp_v[warp] = bv;
            warp_i[warp] = bi;
            warp_b[warp] = bb;
        }
        __syncthreads();
        if (tid == 0u) {
            float tv = -INFINITY;
            unsigned int ti = 0xffffffffu;
            unsigned int tb = 0xffffffffu;
            for (int w = 0; w < 8; ++w) {
                float ov = warp_v[w];
                unsigned int oi = warp_i[w];
                unsigned int ob = warp_b[w];
                if (oi != 0xffffffffu && (ti == 0xffffffffu || ov > tv || (ov == tv && oi < ti))) {
                    tv = ov;
                    ti = oi;
                    tb = ob;
                }
            }
            out_ids[out_base + pass] = ti;
            out_vals[out_base + pass] = tv;
            win_blk_sh = tb;
        }
        __syncthreads();
        unsigned int wb = win_blk_sh;
        if (wb != 0xffffffffu && (wb & 255u) == tid) {
            unsigned int c = wb >> 8;
            unsigned int next_p = cur[c] + 1u;
            cur[c] = next_p;
            if (next_p < k) {
                size_t off = ((size_t)slot * blocks_per_row + wb) * k + next_p;
                head_v[c] = part_vals[off];
                head_i[c] = part_ids[off];
            } else {
                head_v[c] = -INFINITY;
                head_i[c] = 0xffffffffu;
            }
        }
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
                                             unsigned int head_dim, unsigned int window, unsigned int ring_cap,
                                             unsigned int pos, unsigned int block_size, unsigned int is_causal,
                                             const unsigned int* d_pos) {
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

    unsigned int base_pos = d_pos ? *d_pos : pos;
    unsigned int q_pos = base_pos + t;
    unsigned int ctx_start = (q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    if (ctx_start > base_pos) ctx_start = base_pos;
    unsigned int ctx_len = base_pos - ctx_start;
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
            unsigned int slot = (ctx_start + idx) % ring_cap;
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
                                                          unsigned int kv_cap, const unsigned int* d_start_pos) {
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
    unsigned int base_pos = d_start_pos ? *d_start_pos : start_pos;
    unsigned int pos = base_pos + b;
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

// --- GQA-16 BF16 Tensor-Core Causal+Window FlashAttention (`head_dim == 128`, `n_heads / n_kv == 16`) ---
//
// Each 128-thread CTA (4 warps) processes 1 KV head (all 16 Q heads in its GQA group) x 4 query
// tokens, streaming KV in 32-token tiles through 18.5 KB of shared memory. Each warp holds its
// `[16, 128]` Q matrix in BF16 registers (`q_reg[8][4]`) and accumulates `[16, 128]` O in F32
// registers (`o_acc[16][4]`), achieving 64x KV reuse and native `m16n8k16` Tensor-Core throughput.
// Output gating (`* sigmoid(attn_gate)`) is fused on store.

template <bool IS_NVFP4>
__device__ __forceinline__ void mg_attn_prefill_tc_impl(const float* q, const unsigned short* k_ring,
                                                        const unsigned short* v_ring, const unsigned char* k_codes,
                                                        const unsigned char* k_scales, const unsigned char* v_codes,
                                                        const unsigned char* v_scales, const float* attn_gate,
                                                        float* out, unsigned int n_heads, unsigned int n_kv,
                                                        unsigned int kv_cap, unsigned int start_pos,
                                                        unsigned int window, unsigned int batch) {
    __shared__ alignas(16) unsigned short k_sh[32][136];
    __shared__ alignas(16) unsigned short v_sh[128][40];

    unsigned int kvh = blockIdx.x;
    unsigned int b_base = blockIdx.y * 4u;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5; // 0..3 -> 4 query tokens
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;         // 0..7
    unsigned int t2 = (lane & 3u) << 1; // 0, 2, 4, 6

    unsigned int b = b_base + warp;
    bool b_valid = b < batch;
    unsigned int h_base = kvh * 16u;

    // Preload this warp's Q[16, 128] into BF16 m16n8k16 A-fragment registers.
    unsigned int q_reg[8][4];
    if (b_valid) {
        size_t q_off0 = ((size_t)b * n_heads + h_base + g) * 128u;
        size_t q_off1 = ((size_t)b * n_heads + h_base + g + 8u) * 128u;
#pragma unroll
        for (unsigned int ks = 0u; ks < 8u; ++ks) {
            unsigned int d0 = ks * 16u + t2;
            unsigned int d2 = d0 + 8u;
            float2 q0a = *reinterpret_cast<const float2*>(q + q_off0 + d0);
            float2 q1a = *reinterpret_cast<const float2*>(q + q_off1 + d0);
            float2 q0b = *reinterpret_cast<const float2*>(q + q_off0 + d2);
            float2 q1b = *reinterpret_cast<const float2*>(q + q_off1 + d2);
            q_reg[ks][0] = mg_pack_bf16x2(q0a.x, q0a.y);
            q_reg[ks][1] = mg_pack_bf16x2(q1a.x, q1a.y);
            q_reg[ks][2] = mg_pack_bf16x2(q0b.x, q0b.y);
            q_reg[ks][3] = mg_pack_bf16x2(q1b.x, q1b.y);
        }
    } else {
#pragma unroll
        for (unsigned int ks = 0u; ks < 8u; ++ks) {
            q_reg[ks][0] = 0u;
            q_reg[ks][1] = 0u;
            q_reg[ks][2] = 0u;
            q_reg[ks][3] = 0u;
        }
    }

    unsigned int b_last = b_base + 3u;
    if (b_last >= batch) b_last = batch - 1u;
    unsigned int first_pos = start_pos + b_base;
    unsigned int cta_start = (window == 0u || first_pos + 1u <= window) ? 0u : (first_pos + 1u - window);
    unsigned int cta_end = start_pos + b_last + 1u;

    unsigned int q_pos = start_pos + b;
    unsigned int q_min = (window == 0u || q_pos + 1u <= window) ? 0u : (q_pos + 1u - window);

    const float NEG_INF = -3.402823466e+38f;
    const float inv_sqrt_hd = rsqrtf(128.0f);

    float m0 = NEG_INF, m1 = NEG_INF;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    size_t bf16_kv_stride = (size_t)n_kv * 128u;
    size_t bf16_head_off = (size_t)kvh * 128u;
    size_t fp4_code_stride = (size_t)n_kv * 64u;
    size_t fp4_scale_stride = (size_t)n_kv * 8u;
    size_t fp4_head_code_off = (size_t)kvh * 64u;
    size_t fp4_head_scale_off = (size_t)kvh * 8u;

    for (unsigned int t0 = cta_start; t0 < cta_end; t0 += 32u) {
        unsigned int tile_len = cta_end - t0;
        if (tile_len > 32u) tile_len = 32u;

        // Cooperatively load K[32, 128] and V^T[128, 32] into shared memory.
        if constexpr (!IS_NVFP4) {
            unsigned int j_in = tid >> 4;          // 0..7
            unsigned int d_chunk = (tid & 15u) * 8u; // 0, 8, ..., 120
#pragma unroll
            for (unsigned int jp = 0u; jp < 4u; ++jp) {
                unsigned int j = jp * 8u + j_in;
                if (j < tile_len) {
                    unsigned int slot = (t0 + j) % kv_cap;
                    size_t off = (size_t)slot * bf16_kv_stride + bf16_head_off + d_chunk;
                    *reinterpret_cast<uint4*>(&k_sh[j][d_chunk]) = *reinterpret_cast<const uint4*>(k_ring + off);
                    uint4 vv = *reinterpret_cast<const uint4*>(v_ring + off);
                    v_sh[d_chunk + 0u][j] = (unsigned short)(vv.x & 0xffffu);
                    v_sh[d_chunk + 1u][j] = (unsigned short)(vv.x >> 16);
                    v_sh[d_chunk + 2u][j] = (unsigned short)(vv.y & 0xffffu);
                    v_sh[d_chunk + 3u][j] = (unsigned short)(vv.y >> 16);
                    v_sh[d_chunk + 4u][j] = (unsigned short)(vv.z & 0xffffu);
                    v_sh[d_chunk + 5u][j] = (unsigned short)(vv.z >> 16);
                    v_sh[d_chunk + 6u][j] = (unsigned short)(vv.w & 0xffffu);
                    v_sh[d_chunk + 7u][j] = (unsigned short)(vv.w >> 16);
                } else {
                    *reinterpret_cast<uint4*>(&k_sh[j][d_chunk]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (unsigned int u = 0u; u < 8u; ++u) v_sh[d_chunk + u][j] = 0u;
                }
            }
        } else {
            unsigned int j_in = tid >> 3; // 0..15
            unsigned int blk = tid & 7u;  // 0..7 (16-element NVFP4 block)
            unsigned int d_base = blk * 16u;
#pragma unroll
            for (unsigned int jp = 0u; jp < 2u; ++jp) {
                unsigned int j = jp * 16u + j_in;
                if (j < tile_len) {
                    unsigned int slot = (t0 + j) % kv_cap;
                    size_t coff = (size_t)slot * fp4_code_stride + fp4_head_code_off + (size_t)blk * 8u;
                    size_t soff = (size_t)slot * fp4_scale_stride + fp4_head_scale_off + blk;

                    uint2 kc = *reinterpret_cast<const uint2*>(k_codes + coff);
                    float ks = mg_decode_e4m3(k_scales[soff]);
                    float2 kp0, kp1, kp2, kp3, kp4, kp5, kp6, kp7;
                    mg_decode_e2m1x8(kc.x, kp0, kp1, kp2, kp3);
                    mg_decode_e2m1x8(kc.y, kp4, kp5, kp6, kp7);
                    unsigned int* k_dst = reinterpret_cast<unsigned int*>(&k_sh[j][d_base]);
                    k_dst[0] = mg_pack_bf16x2(kp0.x * ks, kp0.y * ks);
                    k_dst[1] = mg_pack_bf16x2(kp1.x * ks, kp1.y * ks);
                    k_dst[2] = mg_pack_bf16x2(kp2.x * ks, kp2.y * ks);
                    k_dst[3] = mg_pack_bf16x2(kp3.x * ks, kp3.y * ks);
                    k_dst[4] = mg_pack_bf16x2(kp4.x * ks, kp4.y * ks);
                    k_dst[5] = mg_pack_bf16x2(kp5.x * ks, kp5.y * ks);
                    k_dst[6] = mg_pack_bf16x2(kp6.x * ks, kp6.y * ks);
                    k_dst[7] = mg_pack_bf16x2(kp7.x * ks, kp7.y * ks);

                    uint2 vc = *reinterpret_cast<const uint2*>(v_codes + coff);
                    float vs = mg_decode_e4m3(v_scales[soff]);
                    float2 vp0, vp1, vp2, vp3, vp4, vp5, vp6, vp7;
                    mg_decode_e2m1x8(vc.x, vp0, vp1, vp2, vp3);
                    mg_decode_e2m1x8(vc.y, vp4, vp5, vp6, vp7);
                    v_sh[d_base + 0u][j] = mg_f32_to_bf16(vp0.x * vs);
                    v_sh[d_base + 1u][j] = mg_f32_to_bf16(vp0.y * vs);
                    v_sh[d_base + 2u][j] = mg_f32_to_bf16(vp1.x * vs);
                    v_sh[d_base + 3u][j] = mg_f32_to_bf16(vp1.y * vs);
                    v_sh[d_base + 4u][j] = mg_f32_to_bf16(vp2.x * vs);
                    v_sh[d_base + 5u][j] = mg_f32_to_bf16(vp2.y * vs);
                    v_sh[d_base + 6u][j] = mg_f32_to_bf16(vp3.x * vs);
                    v_sh[d_base + 7u][j] = mg_f32_to_bf16(vp3.y * vs);
                    v_sh[d_base + 8u][j] = mg_f32_to_bf16(vp4.x * vs);
                    v_sh[d_base + 9u][j] = mg_f32_to_bf16(vp4.y * vs);
                    v_sh[d_base + 10u][j] = mg_f32_to_bf16(vp5.x * vs);
                    v_sh[d_base + 11u][j] = mg_f32_to_bf16(vp5.y * vs);
                    v_sh[d_base + 12u][j] = mg_f32_to_bf16(vp6.x * vs);
                    v_sh[d_base + 13u][j] = mg_f32_to_bf16(vp6.y * vs);
                    v_sh[d_base + 14u][j] = mg_f32_to_bf16(vp7.x * vs);
                    v_sh[d_base + 15u][j] = mg_f32_to_bf16(vp7.y * vs);
                } else {
                    *reinterpret_cast<uint4*>(&k_sh[j][d_base]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&k_sh[j][d_base + 8u]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (unsigned int u = 0u; u < 16u; ++u) v_sh[d_base + u][j] = 0u;
                }
            }
        }
        __syncthreads();

        // S = Q[16, 128] @ K^T[128, 32] -> [16, 32] in 4 n8 tiles.
        float s[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (unsigned int ks = 0u; ks < 8u; ++ks) {
            unsigned int d0 = ks * 16u + t2;
            unsigned int d2 = d0 + 8u;
#pragma unroll
            for (unsigned int nt = 0u; nt < 4u; ++nt) {
                unsigned int j_row = nt * 8u + g;
                unsigned int kb0 = *reinterpret_cast<const unsigned int*>(&k_sh[j_row][d0]);
                unsigned int kb1 = *reinterpret_cast<const unsigned int*>(&k_sh[j_row][d2]);
                mg_mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2],
                                     q_reg[ks][3], kb0, kb1);
            }
        }

        // Scale, causal + window mask, and tile max for rows `g` and `g + 8`.
        float tm0 = NEG_INF, tm1 = NEG_INF;
        bool v0_arr[4], v1_arr[4];
#pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
            unsigned int t_col0 = t0 + nt * 8u + t2;
            unsigned int t_col1 = t_col0 + 1u;
            bool v0 = b_valid && (t_col0 >= q_min) && (t_col0 <= q_pos);
            bool v1 = b_valid && (t_col1 >= q_min) && (t_col1 <= q_pos);
            v0_arr[nt] = v0;
            v1_arr[nt] = v1;
            s[nt][0] = v0 ? (s[nt][0] * inv_sqrt_hd) : NEG_INF;
            s[nt][1] = v1 ? (s[nt][1] * inv_sqrt_hd) : NEG_INF;
            s[nt][2] = v0 ? (s[nt][2] * inv_sqrt_hd) : NEG_INF;
            s[nt][3] = v1 ? (s[nt][3] * inv_sqrt_hd) : NEG_INF;
            tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        float alpha0 = 1.0f;
        float alpha1 = 1.0f;
        if (tm0 > -3.0e38f) {
            float nm0 = fmaxf(m0, tm0);
            alpha0 = (l0 > 0.0f) ? expf(m0 - nm0) : 0.0f;
            m0 = nm0;
        }
        if (tm1 > -3.0e38f) {
            float nm1 = fmaxf(m1, tm1);
            alpha1 = (l1 > 0.0f) ? expf(m1 - nm1) : 0.0f;
            m1 = nm1;
        }

        float sp0 = 0.0f, sp1 = 0.0f;
        float p[4][4];
#pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
            p[nt][0] = v0_arr[nt] ? expf(s[nt][0] - m0) : 0.0f;
            p[nt][1] = v1_arr[nt] ? expf(s[nt][1] - m0) : 0.0f;
            p[nt][2] = v0_arr[nt] ? expf(s[nt][2] - m1) : 0.0f;
            p[nt][3] = v1_arr[nt] ? expf(s[nt][3] - m1) : 0.0f;
            sp0 += p[nt][0] + p[nt][1];
            sp1 += p[nt][2] + p[nt][3];
        }
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 1);
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 2);
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 1);
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 2);
        l0 = l0 * alpha0 + sp0;
        l1 = l1 * alpha1 + sp1;

#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        // Pack P[16, 32] directly into BF16 m16n8k16 A-fragments (zero shuffles!) and accumulate O += P @ V.
        unsigned int pa0_0 = mg_pack_bf16x2(p[0][0], p[0][1]);
        unsigned int pa1_0 = mg_pack_bf16x2(p[0][2], p[0][3]);
        unsigned int pa2_0 = mg_pack_bf16x2(p[1][0], p[1][1]);
        unsigned int pa3_0 = mg_pack_bf16x2(p[1][2], p[1][3]);

        unsigned int pa0_1 = mg_pack_bf16x2(p[2][0], p[2][1]);
        unsigned int pa1_1 = mg_pack_bf16x2(p[2][2], p[2][3]);
        unsigned int pa2_1 = mg_pack_bf16x2(p[3][0], p[3][1]);
        unsigned int pa3_1 = mg_pack_bf16x2(p[3][2], p[3][3]);

#pragma unroll
        for (unsigned int dt = 0u; dt < 16u; ++dt) {
            unsigned int d_row = dt * 8u + g;
            unsigned int vb0_0 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][t2]);
            unsigned int vb1_0 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][t2 + 8u]);
            mg_mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], pa0_0, pa1_0, pa2_0, pa3_0,
                                 vb0_0, vb1_0);

            unsigned int vb0_1 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][16u + t2]);
            unsigned int vb1_1 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][24u + t2]);
            mg_mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], pa0_1, pa1_1, pa2_1, pa3_1,
                                 vb0_1, vb1_1);
        }
        __syncthreads();
    }

    if (b_valid) {
        float inv_l0 = 1.0f / l0;
        float inv_l1 = 1.0f / l1;
        size_t q_off0 = ((size_t)b * n_heads + h_base + g) * 128u;
        size_t q_off1 = ((size_t)b * n_heads + h_base + g + 8u) * 128u;
#pragma unroll
        for (unsigned int dt = 0u; dt < 16u; ++dt) {
            unsigned int d0 = dt * 8u + t2;
            float2 g0v = *reinterpret_cast<const float2*>(attn_gate + q_off0 + d0);
            float2 o0v = make_float2((o_acc[dt][0] * inv_l0) / (1.0f + expf(-g0v.x)),
                                     (o_acc[dt][1] * inv_l0) / (1.0f + expf(-g0v.y)));
            *reinterpret_cast<float2*>(out + q_off0 + d0) = o0v;

            float2 g1v = *reinterpret_cast<const float2*>(attn_gate + q_off1 + d0);
            float2 o1v = make_float2((o_acc[dt][2] * inv_l1) / (1.0f + expf(-g1v.x)),
                                     (o_acc[dt][3] * inv_l1) / (1.0f + expf(-g1v.y)));
            *reinterpret_cast<float2*>(out + q_off1 + d0) = o1v;
        }
    }
}

// Grid: (n_kv, ceil(batch / 4), 1), Block: (128, 1, 1). Requires `head_dim == 128` and `n_heads == 16 * n_kv`.
extern "C" __global__ void mg_attn_prefill_tc_bf16(const float* q, const unsigned short* k_ring,
                                                   const unsigned short* v_ring, const float* attn_gate, float* out,
                                                   unsigned int n_heads, unsigned int n_kv, unsigned int kv_cap,
                                                   unsigned int start_pos, unsigned int window, unsigned int batch) {
    mg_attn_prefill_tc_impl<false>(q, k_ring, v_ring, nullptr, nullptr, nullptr, nullptr, attn_gate, out, n_heads, n_kv,
                                   kv_cap, start_pos, window, batch);
}

// Grid: (n_kv, ceil(batch / 4), 1), Block: (128, 1, 1). Requires `head_dim == 128` and `n_heads == 16 * n_kv`.
extern "C" __global__ void mg_attn_prefill_tc_nvfp4(const float* q, const unsigned char* k_codes,
                                                    const unsigned char* k_scales, const unsigned char* v_codes,
                                                    const unsigned char* v_scales, const float* attn_gate, float* out,
                                                    unsigned int n_heads, unsigned int n_kv, unsigned int kv_cap,
                                                    unsigned int start_pos, unsigned int window, unsigned int batch) {
    mg_attn_prefill_tc_impl<true>(q, nullptr, nullptr, k_codes, k_scales, v_codes, v_scales, attn_gate, out, n_heads,
                                  n_kv, kv_cap, start_pos, window, batch);
}

// --- GQA-16 BF16 Tensor-Core FlashDecoding Split-K (`1 <= batch <= 31`, `head_dim == 128`, `GQA == 16`) ---
//
// Splits `[cta_start, cta_end)` into `num_splits` KV partitions across `blockIdx.z`, keeping 64x KV
// reuse (16 Q heads x up to 4 query tokens per CTA) and native `m16n8k16` Tensor Cores. Writes
// unnormalized `(part_m, part_l, part_o)` consumed by `mg_attn_ring_gated_reduce`.

template <bool IS_NVFP4>
__device__ __forceinline__ void mg_attn_decode_tc_split_impl(const float* q, const unsigned short* k_ring,
                                                             const unsigned short* v_ring, const unsigned char* k_codes,
                                                             const unsigned char* k_scales,
                                                             const unsigned char* v_codes,
                                                             const unsigned char* v_scales, float* part_m,
                                                             float* part_l, float* part_o, unsigned int n_heads,
                                                             unsigned int n_kv, unsigned int kv_cap,
                                                             unsigned int start_pos, unsigned int window,
                                                             unsigned int batch, unsigned int num_splits) {
    __shared__ alignas(16) unsigned short k_sh[32][136];
    __shared__ alignas(16) unsigned short v_sh[128][40];

    unsigned int kvh = blockIdx.x;
    unsigned int b_base = blockIdx.y * 4u;
    unsigned int split = blockIdx.z;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t2 = (lane & 3u) << 1;

    unsigned int b = b_base + warp;
    bool b_valid = b < batch;
    unsigned int h_base = kvh * 16u;

    unsigned int b_last = b_base + 3u;
    if (b_last >= batch) b_last = batch - 1u;
    unsigned int first_pos = start_pos + b_base;
    unsigned int cta_start = (window == 0u || first_pos + 1u <= window) ? 0u : (first_pos + 1u - window);
    unsigned int cta_end = start_pos + b_last + 1u;

    unsigned int cta_kv_len = cta_end - cta_start;
    unsigned int chunk = (cta_kv_len + num_splits - 1u) / num_splits;
    chunk = (chunk + 31u) & ~31u;
    unsigned int s_start = cta_start + split * chunk;
    unsigned int s_end = s_start + chunk;
    if (s_end > cta_end) s_end = cta_end;

    const float NEG_INF = -3.402823466e+38f;
    size_t idx0 = ((size_t)b * n_heads + h_base + g) * num_splits + split;
    size_t idx1 = ((size_t)b * n_heads + h_base + g + 8u) * num_splits + split;

    if (s_start >= s_end) {
        if (b_valid && (lane & 3u) == 0u) {
            part_m[idx0] = NEG_INF;
            part_l[idx0] = 0.0f;
            part_m[idx1] = NEG_INF;
            part_l[idx1] = 0.0f;
        }
        return;
    }

    unsigned int q_reg[8][4];
    if (b_valid) {
        size_t q_off0 = ((size_t)b * n_heads + h_base + g) * 128u;
        size_t q_off1 = ((size_t)b * n_heads + h_base + g + 8u) * 128u;
#pragma unroll
        for (unsigned int ks = 0u; ks < 8u; ++ks) {
            unsigned int d0 = ks * 16u + t2;
            unsigned int d2 = d0 + 8u;
            float2 q0a = *reinterpret_cast<const float2*>(q + q_off0 + d0);
            float2 q1a = *reinterpret_cast<const float2*>(q + q_off1 + d0);
            float2 q0b = *reinterpret_cast<const float2*>(q + q_off0 + d2);
            float2 q1b = *reinterpret_cast<const float2*>(q + q_off1 + d2);
            q_reg[ks][0] = mg_pack_bf16x2(q0a.x, q0a.y);
            q_reg[ks][1] = mg_pack_bf16x2(q1a.x, q1a.y);
            q_reg[ks][2] = mg_pack_bf16x2(q0b.x, q0b.y);
            q_reg[ks][3] = mg_pack_bf16x2(q1b.x, q1b.y);
        }
    } else {
#pragma unroll
        for (unsigned int ks = 0u; ks < 8u; ++ks) {
            q_reg[ks][0] = 0u;
            q_reg[ks][1] = 0u;
            q_reg[ks][2] = 0u;
            q_reg[ks][3] = 0u;
        }
    }

    unsigned int q_pos = start_pos + b;
    unsigned int q_min = (window == 0u || q_pos + 1u <= window) ? 0u : (q_pos + 1u - window);
    const float inv_sqrt_hd = rsqrtf(128.0f);

    float m0 = NEG_INF, m1 = NEG_INF;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    size_t bf16_kv_stride = (size_t)n_kv * 128u;
    size_t bf16_head_off = (size_t)kvh * 128u;
    size_t fp4_code_stride = (size_t)n_kv * 64u;
    size_t fp4_scale_stride = (size_t)n_kv * 8u;
    size_t fp4_head_code_off = (size_t)kvh * 64u;
    size_t fp4_head_scale_off = (size_t)kvh * 8u;

    for (unsigned int t0 = s_start; t0 < s_end; t0 += 32u) {
        unsigned int tile_len = s_end - t0;
        if (tile_len > 32u) tile_len = 32u;

        if constexpr (!IS_NVFP4) {
            unsigned int j_in = tid >> 4;
            unsigned int d_chunk = (tid & 15u) * 8u;
#pragma unroll
            for (unsigned int jp = 0u; jp < 4u; ++jp) {
                unsigned int j = jp * 8u + j_in;
                if (j < tile_len) {
                    unsigned int slot = (t0 + j) % kv_cap;
                    size_t off = (size_t)slot * bf16_kv_stride + bf16_head_off + d_chunk;
                    *reinterpret_cast<uint4*>(&k_sh[j][d_chunk]) = *reinterpret_cast<const uint4*>(k_ring + off);
                    uint4 vv = *reinterpret_cast<const uint4*>(v_ring + off);
                    v_sh[d_chunk + 0u][j] = (unsigned short)(vv.x & 0xffffu);
                    v_sh[d_chunk + 1u][j] = (unsigned short)(vv.x >> 16);
                    v_sh[d_chunk + 2u][j] = (unsigned short)(vv.y & 0xffffu);
                    v_sh[d_chunk + 3u][j] = (unsigned short)(vv.y >> 16);
                    v_sh[d_chunk + 4u][j] = (unsigned short)(vv.z & 0xffffu);
                    v_sh[d_chunk + 5u][j] = (unsigned short)(vv.z >> 16);
                    v_sh[d_chunk + 6u][j] = (unsigned short)(vv.w & 0xffffu);
                    v_sh[d_chunk + 7u][j] = (unsigned short)(vv.w >> 16);
                } else {
                    *reinterpret_cast<uint4*>(&k_sh[j][d_chunk]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (unsigned int u = 0u; u < 8u; ++u) v_sh[d_chunk + u][j] = 0u;
                }
            }
        } else {
            unsigned int j_in = tid >> 3;
            unsigned int blk = tid & 7u;
            unsigned int d_base = blk * 16u;
#pragma unroll
            for (unsigned int jp = 0u; jp < 2u; ++jp) {
                unsigned int j = jp * 16u + j_in;
                if (j < tile_len) {
                    unsigned int slot = (t0 + j) % kv_cap;
                    size_t coff = (size_t)slot * fp4_code_stride + fp4_head_code_off + (size_t)blk * 8u;
                    size_t soff = (size_t)slot * fp4_scale_stride + fp4_head_scale_off + blk;

                    uint2 kc = *reinterpret_cast<const uint2*>(k_codes + coff);
                    float ks = mg_decode_e4m3(k_scales[soff]);
                    float2 kp0, kp1, kp2, kp3, kp4, kp5, kp6, kp7;
                    mg_decode_e2m1x8(kc.x, kp0, kp1, kp2, kp3);
                    mg_decode_e2m1x8(kc.y, kp4, kp5, kp6, kp7);
                    unsigned int* k_dst = reinterpret_cast<unsigned int*>(&k_sh[j][d_base]);
                    k_dst[0] = mg_pack_bf16x2(kp0.x * ks, kp0.y * ks);
                    k_dst[1] = mg_pack_bf16x2(kp1.x * ks, kp1.y * ks);
                    k_dst[2] = mg_pack_bf16x2(kp2.x * ks, kp2.y * ks);
                    k_dst[3] = mg_pack_bf16x2(kp3.x * ks, kp3.y * ks);
                    k_dst[4] = mg_pack_bf16x2(kp4.x * ks, kp4.y * ks);
                    k_dst[5] = mg_pack_bf16x2(kp5.x * ks, kp5.y * ks);
                    k_dst[6] = mg_pack_bf16x2(kp6.x * ks, kp6.y * ks);
                    k_dst[7] = mg_pack_bf16x2(kp7.x * ks, kp7.y * ks);

                    uint2 vc = *reinterpret_cast<const uint2*>(v_codes + coff);
                    float vs = mg_decode_e4m3(v_scales[soff]);
                    float2 vp0, vp1, vp2, vp3, vp4, vp5, vp6, vp7;
                    mg_decode_e2m1x8(vc.x, vp0, vp1, vp2, vp3);
                    mg_decode_e2m1x8(vc.y, vp4, vp5, vp6, vp7);
                    v_sh[d_base + 0u][j] = mg_f32_to_bf16(vp0.x * vs);
                    v_sh[d_base + 1u][j] = mg_f32_to_bf16(vp0.y * vs);
                    v_sh[d_base + 2u][j] = mg_f32_to_bf16(vp1.x * vs);
                    v_sh[d_base + 3u][j] = mg_f32_to_bf16(vp1.y * vs);
                    v_sh[d_base + 4u][j] = mg_f32_to_bf16(vp2.x * vs);
                    v_sh[d_base + 5u][j] = mg_f32_to_bf16(vp2.y * vs);
                    v_sh[d_base + 6u][j] = mg_f32_to_bf16(vp3.x * vs);
                    v_sh[d_base + 7u][j] = mg_f32_to_bf16(vp3.y * vs);
                    v_sh[d_base + 8u][j] = mg_f32_to_bf16(vp4.x * vs);
                    v_sh[d_base + 9u][j] = mg_f32_to_bf16(vp4.y * vs);
                    v_sh[d_base + 10u][j] = mg_f32_to_bf16(vp5.x * vs);
                    v_sh[d_base + 11u][j] = mg_f32_to_bf16(vp5.y * vs);
                    v_sh[d_base + 12u][j] = mg_f32_to_bf16(vp6.x * vs);
                    v_sh[d_base + 13u][j] = mg_f32_to_bf16(vp6.y * vs);
                    v_sh[d_base + 14u][j] = mg_f32_to_bf16(vp7.x * vs);
                    v_sh[d_base + 15u][j] = mg_f32_to_bf16(vp7.y * vs);
                } else {
                    *reinterpret_cast<uint4*>(&k_sh[j][d_base]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&k_sh[j][d_base + 8u]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                    for (unsigned int u = 0u; u < 16u; ++u) v_sh[d_base + u][j] = 0u;
                }
            }
        }
        __syncthreads();

        float s[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (unsigned int ks = 0u; ks < 8u; ++ks) {
            unsigned int d0 = ks * 16u + t2;
            unsigned int d2 = d0 + 8u;
#pragma unroll
            for (unsigned int nt = 0u; nt < 4u; ++nt) {
                unsigned int j_row = nt * 8u + g;
                unsigned int kb0 = *reinterpret_cast<const unsigned int*>(&k_sh[j_row][d0]);
                unsigned int kb1 = *reinterpret_cast<const unsigned int*>(&k_sh[j_row][d2]);
                mg_mma_m16n8k16_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2],
                                     q_reg[ks][3], kb0, kb1);
            }
        }

        float tm0 = NEG_INF, tm1 = NEG_INF;
        bool v0_arr[4], v1_arr[4];
#pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
            unsigned int t_col0 = t0 + nt * 8u + t2;
            unsigned int t_col1 = t_col0 + 1u;
            bool v0 = b_valid && (t_col0 < s_end) && (t_col0 >= q_min) && (t_col0 <= q_pos);
            bool v1 = b_valid && (t_col1 < s_end) && (t_col1 >= q_min) && (t_col1 <= q_pos);
            v0_arr[nt] = v0;
            v1_arr[nt] = v1;
            s[nt][0] = v0 ? (s[nt][0] * inv_sqrt_hd) : NEG_INF;
            s[nt][1] = v1 ? (s[nt][1] * inv_sqrt_hd) : NEG_INF;
            s[nt][2] = v0 ? (s[nt][2] * inv_sqrt_hd) : NEG_INF;
            s[nt][3] = v1 ? (s[nt][3] * inv_sqrt_hd) : NEG_INF;
            tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        float alpha0 = 1.0f;
        float alpha1 = 1.0f;
        if (tm0 > -3.0e38f) {
            float nm0 = fmaxf(m0, tm0);
            alpha0 = (l0 > 0.0f) ? expf(m0 - nm0) : 0.0f;
            m0 = nm0;
        }
        if (tm1 > -3.0e38f) {
            float nm1 = fmaxf(m1, tm1);
            alpha1 = (l1 > 0.0f) ? expf(m1 - nm1) : 0.0f;
            m1 = nm1;
        }

        float sp0 = 0.0f, sp1 = 0.0f;
        float p[4][4];
#pragma unroll
        for (unsigned int nt = 0u; nt < 4u; ++nt) {
            p[nt][0] = v0_arr[nt] ? expf(s[nt][0] - m0) : 0.0f;
            p[nt][1] = v1_arr[nt] ? expf(s[nt][1] - m0) : 0.0f;
            p[nt][2] = v0_arr[nt] ? expf(s[nt][2] - m1) : 0.0f;
            p[nt][3] = v1_arr[nt] ? expf(s[nt][3] - m1) : 0.0f;
            sp0 += p[nt][0] + p[nt][1];
            sp1 += p[nt][2] + p[nt][3];
        }
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 1);
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 2);
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 1);
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 2);
        l0 = l0 * alpha0 + sp0;
        l1 = l1 * alpha1 + sp1;

#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        unsigned int pa0_0 = mg_pack_bf16x2(p[0][0], p[0][1]);
        unsigned int pa1_0 = mg_pack_bf16x2(p[0][2], p[0][3]);
        unsigned int pa2_0 = mg_pack_bf16x2(p[1][0], p[1][1]);
        unsigned int pa3_0 = mg_pack_bf16x2(p[1][2], p[1][3]);

        unsigned int pa0_1 = mg_pack_bf16x2(p[2][0], p[2][1]);
        unsigned int pa1_1 = mg_pack_bf16x2(p[2][2], p[2][3]);
        unsigned int pa2_1 = mg_pack_bf16x2(p[3][0], p[3][1]);
        unsigned int pa3_1 = mg_pack_bf16x2(p[3][2], p[3][3]);

#pragma unroll
        for (unsigned int dt = 0u; dt < 16u; ++dt) {
            unsigned int d_row = dt * 8u + g;
            unsigned int vb0_0 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][t2]);
            unsigned int vb1_0 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][t2 + 8u]);
            mg_mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], pa0_0, pa1_0, pa2_0, pa3_0,
                                 vb0_0, vb1_0);

            unsigned int vb0_1 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][16u + t2]);
            unsigned int vb1_1 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][24u + t2]);
            mg_mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], pa0_1, pa1_1, pa2_1, pa3_1,
                                 vb0_1, vb1_1);
        }
        __syncthreads();
    }

    if (b_valid) {
        if ((lane & 3u) == 0u) {
            part_m[idx0] = m0;
            part_l[idx0] = l0;
            part_m[idx1] = m1;
            part_l[idx1] = l1;
        }
        if (l0 > 0.0f) {
            float* po0 = part_o + idx0 * 128u;
#pragma unroll
            for (unsigned int dt = 0u; dt < 16u; ++dt) {
                *reinterpret_cast<float2*>(po0 + dt * 8u + t2) = make_float2(o_acc[dt][0], o_acc[dt][1]);
            }
        }
        if (l1 > 0.0f) {
            float* po1 = part_o + idx1 * 128u;
#pragma unroll
            for (unsigned int dt = 0u; dt < 16u; ++dt) {
                *reinterpret_cast<float2*>(po1 + dt * 8u + t2) = make_float2(o_acc[dt][2], o_acc[dt][3]);
            }
        }
    }
}

// Grid: (n_kv, ceil(batch / 4), num_splits), Block: (128, 1, 1).
extern "C" __global__ void mg_attn_decode_tc_split_bf16(const float* q, const unsigned short* k_ring,
                                                        const unsigned short* v_ring, float* part_m, float* part_l,
                                                        float* part_o, unsigned int n_heads, unsigned int n_kv,
                                                        unsigned int kv_cap, unsigned int start_pos,
                                                        unsigned int window, unsigned int batch,
                                                        unsigned int num_splits, const unsigned int* d_start_pos) {
    unsigned int sp = d_start_pos ? *d_start_pos : start_pos;
    mg_attn_decode_tc_split_impl<false>(q, k_ring, v_ring, nullptr, nullptr, nullptr, nullptr, part_m, part_l, part_o,
                                        n_heads, n_kv, kv_cap, sp, window, batch, num_splits);
}

// Grid: (n_kv, ceil(batch / 4), num_splits), Block: (128, 1, 1).
extern "C" __global__ void mg_attn_decode_tc_split_nvfp4(const float* q, const unsigned char* k_codes,
                                                         const unsigned char* k_scales, const unsigned char* v_codes,
                                                         const unsigned char* v_scales, float* part_m, float* part_l,
                                                         float* part_o, unsigned int n_heads, unsigned int n_kv,
                                                         unsigned int kv_cap, unsigned int start_pos,
                                                         unsigned int window, unsigned int batch,
                                                         unsigned int num_splits, const unsigned int* d_start_pos) {
    unsigned int sp = d_start_pos ? *d_start_pos : start_pos;
    mg_attn_decode_tc_split_impl<true>(q, nullptr, nullptr, k_codes, k_scales, v_codes, v_scales, part_m, part_l,
                                       part_o, n_heads, n_kv, kv_cap, sp, window, batch, num_splits);
}

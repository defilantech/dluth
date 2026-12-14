// DeepSeek-V4.1-Flash ahead-of-time Blackwell (sm_121a) CUDA kernels.
//
// Every kernel accumulates in f32 and matches the CPU reference oracle in
// `dluth-kernels` (`blockfloat`, `deepseek_hc`, `deepseek_attn`, `deepseek_engram`, `moe`).
// All helpers are prefixed with `ds_` because `build.rs` includes every `kernels/*.cu`
// into a single translation unit.

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float ds_bf16_to_f32(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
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

// Native Blackwell (sm_121a) E4M3 FP8x2 -> float2 decode (exact for all finite E4M3).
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

// MXFP4 GEMV (`codes: [rows, cols/2]`, `scales: [rows, cols/32]`, `x_q: [cols]` already block-32
// FP4-quantized) with `accumulate` flag (`0` writes `out[row] = sum`, `1` does `out[row] += sum`).
// Grid: `(rows, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_mxfp4_matvec(
    const unsigned char* codes,
    const unsigned char* scales,
    const float* x_q,
    float* out,
    unsigned int rows,
    unsigned int cols,
    unsigned int accumulate
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int lane = threadIdx.x;
    unsigned int blocks = cols >> 5;
    const unsigned char* row_codes = codes + (size_t)row * (cols >> 1);
    const unsigned char* row_scales = scales + (size_t)row * blocks;

    float acc = 0.0f;
    for (unsigned int b = lane; b < blocks; b += 32u) {
        float w_scale = ds_e8m0_to_f32(row_scales[b]);
        const unsigned int* words = reinterpret_cast<const unsigned int*>(row_codes + (b << 4));
        const float* xb = x_q + (b << 5);
        float block_sum = 0.0f;
        #pragma unroll
        for (unsigned int w = 0; w < 4u; ++w) {
            float2 p0, p1, p2, p3;
            ds_decode_e2m1x8(words[w], p0, p1, p2, p3);
            unsigned int off = w << 3;
            block_sum += p0.x * xb[off + 0] + p0.y * xb[off + 1];
            block_sum += p1.x * xb[off + 2] + p1.y * xb[off + 3];
            block_sum += p2.x * xb[off + 4] + p2.y * xb[off + 5];
            block_sum += p3.x * xb[off + 6] + p3.y * xb[off + 7];
        }
        acc += block_sum * w_scale;
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        if (accumulate) {
            out[row] += acc;
        } else {
            out[row] = acc;
        }
    }
}

// 2D [32, 32] FP8 + UE8M0 GEMV (`values: [rows, cols]`, `scales: [rows/32, cols/32]`,
// `x_q: [cols]` already block-32 FP8-quantized).
// Grid: `(rows, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_fp8_block2d_matvec(
    const unsigned char* values,
    const unsigned char* scales,
    const float* x_q,
    float* out,
    unsigned int rows,
    unsigned int cols,
    unsigned int accumulate
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int lane = threadIdx.x;
    unsigned int col_blocks = cols >> 5;
    unsigned int row_block = row >> 5;
    const unsigned char* row_vals = values + (size_t)row * cols;
    const unsigned char* row_scales = scales + (size_t)row_block * col_blocks;

    float acc = 0.0f;
    for (unsigned int b = lane; b < col_blocks; b += 32u) {
        float w_scale = ds_e8m0_to_f32(row_scales[b]);
        const unsigned char* vb = row_vals + (b << 5);
        const float* xb = x_q + (b << 5);
        float block_sum = 0.0f;
        #pragma unroll
        for (unsigned int j = 0; j < 32u; j += 2u) {
            float2 p = ds_decode_e4m3x2(vb[j], vb[j + 1]);
            block_sum += p.x * xb[j] + p.y * xb[j + 1];
        }
        acc += block_sum * w_scale;
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        if (accumulate) {
            out[row] += acc;
        } else {
            out[row] = acc;
        }
    }
}

// BF16 GEMV (`weight: [rows, cols]` as u16 BF16, `x: [cols]`, `out: [rows]`).
// Grid: `(rows, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_bf16_matvec(
    const unsigned short* weight,
    const float* x,
    float* out,
    unsigned int rows,
    unsigned int cols,
    unsigned int accumulate
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    unsigned int lane = threadIdx.x;
    const unsigned short* wrow = weight + (size_t)row * cols;
    float acc = 0.0f;
    for (unsigned int c = lane; c < cols; c += 32u) {
        acc += ds_bf16_to_f32(wrow[c]) * x[c];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        if (accumulate) {
            out[row] += acc;
        } else {
            out[row] = acc;
        }
    }
}

// Single-vector FP32 RMSNorm: `out[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]`.
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_rmsnorm(
    const float* x,
    const float* weight,
    float* out,
    unsigned int n,
    float eps
) {
    __shared__ float warp_sum[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    float local = 0.0f;
    for (unsigned int i = tid; i < n; i += 256u) {
        float v = x[i];
        local += v * v;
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

// Clamped SwiGLU multiplied by expert routing weight `scale`.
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

// Forward (`inverse == 0`) or inverse (`inverse != 0`) interleaved trailing-`rope_dim` YaRN RoPE.
// Grid: `(n_heads, 1, 1)`, Block: `(rope_dim / 2, 1, 1)`.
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
    unsigned int pair = threadIdx.x;
    unsigned int half = rope_dim >> 1;
    if (h >= n_heads || pair >= half) return;
    float angle = (float)pos * freqs[pair];
    float s, c;
    sincosf(angle, &s, &c);
    if (inverse) s = -s;
    unsigned int base = h * head_dim + (head_dim - rope_dim) + (pair << 1);
    float a = x[base];
    float b = x[base + 1];
    x[base] = a * c - b * s;
    x[base + 1] = a * s + b * c;
}

// Multi-stream mHC pre-collapse: `out[j] = sum_s pre[s] * streams[s * hidden + j]`.
// Grid: `((hidden + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void ds_hc_pre(
    const float* streams,
    const float* pre,
    float* out,
    unsigned int hc_mult,
    unsigned int hidden
) {
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= hidden) return;
    float acc = 0.0f;
    for (unsigned int s = 0; s < hc_mult; ++s) {
        acc += pre[s] * streams[s * hidden + j];
    }
    out[j] = acc;
}

// Multi-stream mHC post-mix: `next[dst * hidden + j] = post[dst] * sub_out[j] + sum_src comb[src * hc + dst] * streams[src * hidden + j]`.
// Grid: `((hidden + 255) / 256, hc_mult, 1)`, Block: `(256, 1, 1)`.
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
    float acc = post[dst] * sub_out[j];
    for (unsigned int src = 0; src < hc_mult; ++src) {
        acc += comb[src * hc_mult + dst] * streams[src * hidden + j];
    }
    next_streams[dst * hidden + j] = acc;
}

// Indexer ReLU dot-product scores across `index_n_heads` heads for `comp_len` compressed slots.
// Grid: `(comp_len, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_indexer_scores(
    const float* iq,
    const float* ik,
    const float* iw,
    float* scores,
    unsigned int index_n_heads,
    unsigned int index_head_dim,
    unsigned int comp_len
) {
    unsigned int t = blockIdx.x;
    if (t >= comp_len) return;
    unsigned int lane = threadIdx.x;
    const float* k_row = ik + (size_t)t * index_head_dim;
    float total = 0.0f;
    for (unsigned int h = 0; h < index_n_heads; ++h) {
        const float* q_row = iq + (size_t)h * index_head_dim;
        float dot = 0.0f;
        for (unsigned int d = lane; d < index_head_dim; d += 32u) {
            dot += q_row[d] * k_row[d];
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (lane == 0 && dot > 0.0f) {
            total += dot * iw[h];
        }
    }
    if (lane == 0) {
        scores[t] = total;
    }
}

// Sparse causal attention over gathered KV indices (`all_idxs[0..n_slots]`) with `attn_sink`.
// Grid: `(n_heads, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_sparse_attn_token(
    const float* q,
    const float* kv_buf,
    const float* attn_sink,
    const int* all_idxs,
    float* out,
    unsigned int n_heads,
    unsigned int head_dim,
    unsigned int n_slots,
    float inv_sqrt_d
) {
    unsigned int h = blockIdx.x;
    if (h >= n_heads) return;
    unsigned int lane = threadIdx.x;
    const float* qh = q + (size_t)h * head_dim;
    float* oh = out + (size_t)h * head_dim;

    // Online softmax (exact -1e30 init matching `deepseek_attn::sparse_attn_token`).
    float m = -1e30f;
    float l = 0.0f;
    for (unsigned int d = lane; d < head_dim; d += 32u) {
        oh[d] = 0.0f;
    }
    for (unsigned int s = 0; s < n_slots; ++s) {
        int slot = all_idxs[s];
        if (slot < 0) continue;
        const float* kv = kv_buf + (size_t)slot * head_dim;
        float dot = 0.0f;
        for (unsigned int d = lane; d < head_dim; d += 32u) {
            dot += qh[d] * kv[d];
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        float score = dot * inv_sqrt_d;
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        for (unsigned int d = lane; d < head_dim; d += 32u) {
            oh[d] = oh[d] * alpha + p * kv[d];
        }
        m = m_new;
    }
    float sink_term = expf(attn_sink[h] - m);
    float inv_denom = 1.0f / (l + sink_term);
    for (unsigned int d = lane; d < head_dim; d += 32u) {
        oh[d] *= inv_denom;
    }
}

// Block-diagonal `wo_a` projection (`[o_groups, o_lora_rank, group_in]` in BF16-rounded f32)
// applied to already FP8-quantized `attn_o` (`[o_groups * group_in]`).
// Grid: `(o_groups * o_lora_rank, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void ds_grouped_wo_a(
    const float* attn_o_q,
    const float* wo_a_f32,
    float* wo_mid,
    unsigned int o_groups,
    unsigned int group_in,
    unsigned int o_lora_rank
) {
    unsigned int row_global = blockIdx.x;
    unsigned int total_rows = o_groups * o_lora_rank;
    if (row_global >= total_rows) return;
    unsigned int g = row_global / o_lora_rank;
    unsigned int lane = threadIdx.x;
    const float* x = attn_o_q + (size_t)g * group_in;
    const float* w = wo_a_f32 + (size_t)row_global * group_in;
    float acc = 0.0f;
    for (unsigned int c = lane; c < group_in; c += 32u) {
        acc += w[c] * x[c];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        wo_mid[row_global] = acc;
    }
}

// Signed-sqrt gated Engram injection into `streams[s * hidden .. (s + 1) * hidden]`.
// Grid: `(hc_mult, 1, 1)`, Block: `(256, 1, 1)`.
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
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;

    float* h_stream = streams + (size_t)s * hidden;
    const float* k_in = kv_proj + (size_t)s * hidden;
    const float* v_in = kv_proj + (size_t)hc_mult * hidden;
    const float* qw = q_weight + (size_t)s * hidden;
    const float* kw = k_weight + (size_t)s * hidden;

    float sq_q = 0.0f;
    float sq_k = 0.0f;
    for (unsigned int i = tid; i < hidden; i += 256u) {
        float qv = h_stream[i];
        float kv = k_in[i];
        sq_q += qv * qv;
        sq_k += kv * kv;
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
        dot += qn * kn;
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
        h_stream[i] += gate * v_in[i];
    }
}

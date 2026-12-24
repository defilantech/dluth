// Muse-Glimmer-1.5 ViT-G/14 perception encoder kernels (`sm_121a`).
//
// Implements:
// - `mg_vit_mxfp8_gemm_tc`: Blackwell Tensor Core (`m16n8k16` BF16 MMA) MXFP8 GEMM
//   (`F8_E4M3` weights + `U8` E8M0 block-32 scales) with fused optional bias and residual add;
// - `mg_vit_add_pos_embed`: 4-tap bilinear interpolated position embedding addition (no bias);
// - `mg_vit_permute_rows`: row gather/unpermute for window attention;
// - `mg_vit_axial_rope_qk`: in-place 2D axial RoPE on Q and K (`head_dim % 4 == 0`);
// - `mg_vit_attend_seg_tc_d96`: BF16 Tensor Core bidirectional FlashAttention specialized for
//   `head_dim == 96` (Muse-Glimmer ViT-G/14);
// - `mg_vit_pixel_shuffle`: `2x2` spatial block gather + `(m2, D) -> (D, m2)` transpose;
// - `mg_vit_gelu_exact`: in-place exact-`erf` GELU (no bias);
// - `mg_vit_rmsnorm_plain`: weightless RMSNorm (`perception_emb_norm`).
//
// CPU oracle: `dluth_model::muse_glimmer::CpuMuseGlimmerVision`.

#include "common.cuh"

__device__ __forceinline__ float mg_vit_e8m0_to_f32(unsigned char code) {
    if (code == 0u) return __uint_as_float(1u << 22);
    if (code == 255u) return __uint_as_float(0x7F800000u);
    return __uint_as_float((unsigned int)code << 23);
}

__device__ __forceinline__ float mg_vit_decode_e4m3(unsigned char bits) {
    unsigned int exp = (bits >> 3) & 0xFu;
    unsigned int man = bits & 0x7u;
    float mag;
    if (exp == 0xFu && man == 7u) {
        mag = 0.0f;
    } else if (exp == 0u) {
        mag = (float)man * (1.0f / 512.0f);
    } else {
        float frac = 1.0f + (float)man * 0.125f;
        mag = ldexpf(frac, (int)exp - 7);
    }
    return (bits & 0x80u) ? -mag : mag;
}

__device__ __forceinline__ unsigned short mg_vit_f32_to_bf16(float x) {
    return bf16_nearest(x);
}

__device__ __forceinline__ unsigned int mg_vit_pack_bf16x2(float lo, float hi) {
    unsigned int r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void mg_vit_mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3, unsigned int a0,
                                                         unsigned int a1, unsigned int a2, unsigned int a3,
                                                         unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Tensor Core (`m16n8k16` BF16 MMA) MXFP8 GEMM:
//   y[b, r] = (add_residual ? y[b, r] : 0) + bias[r] + sum_k x[b, k] * decode_mxfp8(w[r, k])
// Requires `cols % 32 == 0`. `bias` may be nullptr.
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (256, 1, 1).
extern "C" __global__ void mg_vit_mxfp8_gemm_tc(const unsigned char* w_fp8, const unsigned char* w_scales,
                                                const float* bias, const float* x, float* y, unsigned int rows,
                                                unsigned int cols, unsigned int batch, unsigned int add_residual) {
    __shared__ unsigned short a_sh[64][68];
    __shared__ unsigned char w_codes_sh[64][64];
    __shared__ unsigned char w_scales_sh[64][2];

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

    size_t scale_stride = cols >> 5;
    unsigned int m_ld = tid >> 4;
    unsigned int k_ld = (tid & 15u) << 2;
    unsigned int wr_load = tid >> 2;
    unsigned int wq_load = tid & 3u;
    unsigned int sr_load = tid >> 1;
    unsigned int sb_load = tid & 1u;
    unsigned int wr_mma = warp * 8u + g;

    for (unsigned int k0 = 0u; k0 < cols; k0 += 64u) {
        // 1. Coalesced 16-byte `uint4` FP8 weight load (64 rows x 64 bytes = 256 uint4s, 1 per thread).
        {
            unsigned int gr = n_base + wr_load;
            unsigned int k_start = k0 + wq_load * 16u;
            uint4* dst = reinterpret_cast<uint4*>(&w_codes_sh[wr_load][wq_load * 16u]);
            if (gr < rows && k_start < cols) {
                // `cols % 32 == 0` guarantees `k_start + 16 <= cols` whenever `k_start < cols`.
                *dst = *reinterpret_cast<const uint4*>(w_fp8 + (size_t)gr * cols + k_start);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // 2. Coalesced E8M0 block scale load (64 rows x 2 blocks = 128 bytes).
        if (tid < 128u) {
            unsigned int gr = n_base + sr_load;
            unsigned int blk = (k0 >> 5) + sb_load;
            w_scales_sh[sr_load][sb_load] =
                (gr < rows && blk < scale_stride) ? w_scales[(size_t)gr * scale_stride + blk] : 0u;
        }
        // 3. Coalesced float4 activation load for active M-subtiles.
        for (unsigned int ms = 0u; ms < m_tiles; ++ms) {
            unsigned int ml = ms * 16u + m_ld;
            if (m_base + ml < batch && k0 + k_ld < cols) {
                float4 fv = *reinterpret_cast<const float4*>(x + (size_t)(m_base + ml) * cols + k0 + k_ld);
                a_sh[ml][k_ld] = mg_vit_f32_to_bf16(fv.x);
                a_sh[ml][k_ld + 1u] = mg_vit_f32_to_bf16(fv.y);
                a_sh[ml][k_ld + 2u] = mg_vit_f32_to_bf16(fv.z);
                a_sh[ml][k_ld + 3u] = mg_vit_f32_to_bf16(fv.w);
            } else {
                a_sh[ml][k_ld] = 0u;
                a_sh[ml][k_ld + 1u] = 0u;
                a_sh[ml][k_ld + 2u] = 0u;
                a_sh[ml][k_ld + 3u] = 0u;
            }
        }
        __syncthreads();

#pragma unroll
        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            if (k0 + sub * 16u >= cols) break;
            unsigned int ks = sub * 16u;
            float sc = mg_vit_e8m0_to_f32(w_scales_sh[wr_mma][sub >> 1]);
            unsigned int w_off = ks + t;
            float w0 = mg_vit_decode_e4m3(w_codes_sh[wr_mma][w_off]) * sc;
            float w1 = mg_vit_decode_e4m3(w_codes_sh[wr_mma][w_off + 1u]) * sc;
            float w2 = mg_vit_decode_e4m3(w_codes_sh[wr_mma][w_off + 8u]) * sc;
            float w3 = mg_vit_decode_e4m3(w_codes_sh[wr_mma][w_off + 9u]) * sc;
            unsigned int b0 = mg_vit_pack_bf16x2(w0, w1);
            unsigned int b1 = mg_vit_pack_bf16x2(w2, w3);

            {
                unsigned int a0 = (unsigned int)a_sh[g][ks + t] | ((unsigned int)a_sh[g][ks + t + 1u] << 16);
                unsigned int a1 = (unsigned int)a_sh[g + 8u][ks + t] | ((unsigned int)a_sh[g + 8u][ks + t + 1u] << 16);
                unsigned int a2 = (unsigned int)a_sh[g][ks + 8u + t] | ((unsigned int)a_sh[g][ks + 9u + t] << 16);
                unsigned int a3 =
                    (unsigned int)a_sh[g + 8u][ks + 8u + t] | ((unsigned int)a_sh[g + 8u][ks + 9u + t] << 16);
                mg_vit_mma_m16n8k16_bf16(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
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
                mg_vit_mma_m16n8k16_bf16(d10, d11, d12, d13, a0, a1, a2, a3, b0, b1);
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
                mg_vit_mma_m16n8k16_bf16(d20, d21, d22, d23, a0, a1, a2, a3, b0, b1);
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
                mg_vit_mma_m16n8k16_bf16(d30, d31, d32, d33, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    unsigned int n0 = n_base + warp * 8u + t;
    float b0_bias = (bias != nullptr && n0 < rows) ? bias[n0] : 0.0f;
    float b1_bias = (bias != nullptr && n0 + 1u < rows) ? bias[n0 + 1u] : 0.0f;
    auto store_pair = [&](unsigned int r, float v0, float v1) {
        if (r < batch) {
            float* yrow = y + (size_t)r * rows;
            if (add_residual) {
                if (n0 < rows) yrow[n0] += v0 + b0_bias;
                if (n0 + 1u < rows) yrow[n0 + 1u] += v1 + b1_bias;
            } else {
                if (n0 < rows) yrow[n0] = v0 + b0_bias;
                if (n0 + 1u < rows) yrow[n0 + 1u] = v1 + b1_bias;
            }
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

// Adds 4-tap bilinearly interpolated `pos_embed` in-place to `x[n_patches, hidden]` (no bias).
extern "C" __global__ void mg_vit_add_pos_embed(float* x, const float* pos_embed, const unsigned int* interp_idx,
                                                const float* interp_wts, unsigned int n_patches, unsigned int hidden) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_patches * hidden;
    if (idx >= total) return;
    unsigned int p = (unsigned int)(idx / hidden);
    unsigned int d = (unsigned int)(idx % hidden);
    float v = x[idx];
    const unsigned int* ids = interp_idx + (size_t)p * 4;
    const float* wts = interp_wts + (size_t)p * 4;
    for (int tap = 0; tap < 4; ++tap) {
        float wt = wts[tap];
        if (wt != 0.0f) {
            v += wt * pos_embed[(size_t)ids[tap] * hidden + d];
        }
    }
    x[idx] = v;
}

// Copies `dst[i, d] = src[index[i], d]` across `[n_rows, dim]`.
extern "C" __global__ void mg_vit_permute_rows(const float* src, float* dst, const unsigned int* index,
                                               unsigned int n_rows, unsigned int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_rows * dim;
    if (idx >= total) return;
    unsigned int r = (unsigned int)(idx / dim);
    unsigned int d = (unsigned int)(idx % dim);
    dst[idx] = src[(size_t)index[r] * dim + d];
}

// Applies axial 2D RoPE in-place to `q[n_tokens, heads * head_dim]` and `k[n_tokens, heads * head_dim]`
// using `pos_ids[n_tokens, 2]`. Grid: (heads, n_tokens, 1), Block: (128, 1, 1).
extern "C" __global__ void mg_vit_axial_rope_qk(float* q, float* k, const unsigned int* pos_ids,
                                                unsigned int n_tokens, unsigned int heads, unsigned int head_dim,
                                                float theta) {
    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    if (head >= heads || t >= n_tokens) return;
    unsigned int hidden = heads * head_dim;
    unsigned int half = head_dim / 2u;
    unsigned int quarter = head_dim / 4u;
    size_t off = (size_t)t * hidden + (size_t)head * head_dim;

    unsigned int p0 = pos_ids[(size_t)t * 2u];
    unsigned int p1 = pos_ids[(size_t)t * 2u + 1u];
    float spatial_dim = (float)half;
    for (unsigned int j = threadIdx.x; j < half; j += blockDim.x) {
        unsigned int axis1 = j >= quarter ? 1u : 0u;
        unsigned int k_idx = axis1 ? (j - quarter) : j;
        float pos = (float)(axis1 ? p1 : p0);
        float freq = 1.0f / powf(theta, (float)(2u * k_idx) / spatial_dim);
        float angle = pos * freq;
        float sn = sinf(angle);
        float cs = cosf(angle);

        float qa = q[off + j];
        float qb = q[off + j + half];
        q[off + j] = qa * cs - qb * sn;
        q[off + j + half] = qa * sn + qb * cs;

        float ka = k[off + j];
        float kb = k[off + j + half];
        k[off + j] = ka * cs - kb * sn;
        k[off + j + half] = ka * sn + kb * cs;
    }
}

// BF16 Tensor Core bidirectional FlashAttention over one segment `[seg_start, seg_end)`
// specialized for `head_dim == 96` (Muse-Glimmer ViT-G/14: 6 exact k16 tiles, 12 exact n8 tiles).
// Grid: `(num_heads, ceil(seg_len / 128), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ void mg_vit_attend_seg_tc_d96(const float* q, const float* k, const float* v, float* out,
                                                    unsigned int seg_start, unsigned int seg_end,
                                                    unsigned int num_heads, float scale) {
    constexpr unsigned int D = 96u;
    constexpr unsigned int BM = 128u;
    constexpr unsigned int BN = 32u;

    __shared__ __align__(16) unsigned short k_sh[BN][104];
    __shared__ __align__(16) unsigned short v_sh[D][40];

    unsigned int head = blockIdx.x;
    unsigned int q_block_start = seg_start + blockIdx.y * BM;
    if (q_block_start >= seg_end) return;

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int group = lane >> 2;
    unsigned int tin = lane & 3u;

    size_t token_stride = (size_t)num_heads * D;
    size_t head_off = (size_t)head * D;

    unsigned int q_row0 = q_block_start + warp * 16u + group;
    unsigned int q_row1 = q_row0 + 8u;
    const float* q_ptr0 = (q_row0 < seg_end) ? (q + (size_t)q_row0 * token_stride + head_off) : nullptr;
    const float* q_ptr1 = (q_row1 < seg_end) ? (q + (size_t)q_row1 * token_stride + head_off) : nullptr;

    unsigned int q_reg[6][4];
#pragma unroll
    for (unsigned int kt = 0; kt < 6u; ++kt) {
        unsigned int d_lo = kt * 16u + 2u * tin;
        unsigned int d_hi = d_lo + 8u;
        float a0_0 = q_ptr0 ? q_ptr0[d_lo] : 0.0f;
        float a0_1 = q_ptr0 ? q_ptr0[d_lo + 1u] : 0.0f;
        float a1_0 = q_ptr1 ? q_ptr1[d_lo] : 0.0f;
        float a1_1 = q_ptr1 ? q_ptr1[d_lo + 1u] : 0.0f;
        float a2_0 = q_ptr0 ? q_ptr0[d_hi] : 0.0f;
        float a2_1 = q_ptr0 ? q_ptr0[d_hi + 1u] : 0.0f;
        float a3_0 = q_ptr1 ? q_ptr1[d_hi] : 0.0f;
        float a3_1 = q_ptr1 ? q_ptr1[d_hi + 1u] : 0.0f;
        q_reg[kt][0] = mg_vit_pack_bf16x2(a0_0, a0_1);
        q_reg[kt][1] = mg_vit_pack_bf16x2(a1_0, a1_1);
        q_reg[kt][2] = mg_vit_pack_bf16x2(a2_0, a2_1);
        q_reg[kt][3] = mg_vit_pack_bf16x2(a3_0, a3_1);
    }

    float m0 = -INFINITY;
    float l0 = 0.0f;
    float m1 = -INFINITY;
    float l1 = 0.0f;
    float o_acc[12][4];
#pragma unroll
    for (unsigned int dt = 0; dt < 12u; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    for (unsigned int k_base = seg_start; k_base < seg_end; k_base += BN) {
        for (unsigned int idx = tid; idx < BN * D; idx += 256u) {
            unsigned int kr = idx / D;
            unsigned int d = idx % D;
            unsigned int k_tok = k_base + kr;
            unsigned short kval = 0u;
            unsigned short vval = 0u;
            if (k_tok < seg_end) {
                size_t off = (size_t)k_tok * token_stride + head_off + d;
                kval = bf16_nearest(k[off]);
                vval = bf16_nearest(v[off]);
            }
            k_sh[kr][d] = kval;
            v_sh[d][kr] = vval;
        }
        __syncthreads();

        float s_acc[4][4];
#pragma unroll
        for (unsigned int nt = 0; nt < 4u; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
#pragma unroll
        for (unsigned int kt = 0; kt < 6u; ++kt) {
            unsigned int k_off0 = kt * 16u + 2u * tin;
            unsigned int k_off1 = k_off0 + 8u;
#pragma unroll
            for (unsigned int nt = 0; nt < 4u; ++nt) {
                unsigned int k_row = nt * 8u + group;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&k_sh[k_row][k_off0]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&k_sh[k_row][k_off1]);
                mg_vit_mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3], q_reg[kt][0],
                                         q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
            }
        }

        float tile_m0 = -INFINITY;
        float tile_m1 = -INFINITY;
#pragma unroll
        for (unsigned int nt = 0; nt < 4u; ++nt) {
            unsigned int col0 = k_base + nt * 8u + 2u * tin;
            unsigned int col1 = col0 + 1u;
            s_acc[nt][0] = (col0 < seg_end) ? (s_acc[nt][0] * scale) : -INFINITY;
            s_acc[nt][1] = (col1 < seg_end) ? (s_acc[nt][1] * scale) : -INFINITY;
            s_acc[nt][2] = (col0 < seg_end) ? (s_acc[nt][2] * scale) : -INFINITY;
            s_acc[nt][3] = (col1 < seg_end) ? (s_acc[nt][3] * scale) : -INFINITY;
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
        for (unsigned int dt = 0; dt < 12u; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        float tile_l0 = 0.0f;
        float tile_l1 = 0.0f;
        float p_val[4][4];
#pragma unroll
        for (unsigned int nt = 0; nt < 4u; ++nt) {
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
        p_a[0][0] = mg_vit_pack_bf16x2(p_val[0][0], p_val[0][1]);
        p_a[0][1] = mg_vit_pack_bf16x2(p_val[0][2], p_val[0][3]);
        p_a[0][2] = mg_vit_pack_bf16x2(p_val[1][0], p_val[1][1]);
        p_a[0][3] = mg_vit_pack_bf16x2(p_val[1][2], p_val[1][3]);
        p_a[1][0] = mg_vit_pack_bf16x2(p_val[2][0], p_val[2][1]);
        p_a[1][1] = mg_vit_pack_bf16x2(p_val[2][2], p_val[2][3]);
        p_a[1][2] = mg_vit_pack_bf16x2(p_val[3][0], p_val[3][1]);
        p_a[1][3] = mg_vit_pack_bf16x2(p_val[3][2], p_val[3][3]);

#pragma unroll
        for (unsigned int kp = 0; kp < 2u; ++kp) {
            unsigned int v_off0 = kp * 16u + 2u * tin;
            unsigned int v_off1 = v_off0 + 8u;
#pragma unroll
            for (unsigned int dt = 0; dt < 12u; ++dt) {
                unsigned int d_row = dt * 8u + group;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][v_off0]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][v_off1]);
                mg_vit_mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], p_a[kp][0], p_a[kp][1],
                                         p_a[kp][2], p_a[kp][3], b0, b1);
            }
        }
        __syncthreads();
    }

    float inv0 = 1.0f / l0;
    float inv1 = 1.0f / l1;
    if (q_row0 < seg_end) {
        float* dst0 = out + (size_t)q_row0 * token_stride + head_off;
#pragma unroll
        for (unsigned int dt = 0; dt < 12u; ++dt) {
            unsigned int d = dt * 8u + 2u * tin;
            dst0[d] = o_acc[dt][0] * inv0;
            dst0[d + 1u] = o_acc[dt][1] * inv0;
        }
    }
    if (q_row1 < seg_end) {
        float* dst1 = out + (size_t)q_row1 * token_stride + head_off;
#pragma unroll
        for (unsigned int dt = 0; dt < 12u; ++dt) {
            unsigned int d = dt * 8u + 2u * tin;
            dst1[d] = o_acc[dt][2] * inv1;
            dst1[d + 1u] = o_acc[dt][3] * inv1;
        }
    }
}

// Gathers `shuffle_index[t * m2 + s]` from `src[seq, d]` and writes channel-major `(D, m2)`:
//   dst[t * (d * m2) + c * m2 + s] = src[shuffle_index[t * m2 + s] * d + c]
extern "C" __global__ void mg_vit_pixel_shuffle(const float* src, float* dst, const unsigned int* shuffle_index,
                                                unsigned int n_merged, unsigned int m2, unsigned int d) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t out_dim = (size_t)d * m2;
    size_t total = (size_t)n_merged * out_dim;
    if (idx >= total) return;
    unsigned int t = (unsigned int)(idx / out_dim);
    unsigned int rem = (unsigned int)(idx % out_dim);
    unsigned int c = rem / m2;
    unsigned int s = rem % m2;
    unsigned int patch_idx = shuffle_index[(size_t)t * m2 + s];
    dst[idx] = src[(size_t)patch_idx * d + c];
}

// In-place exact-erf GELU (no bias) across `n` floats.
extern "C" __global__ void mg_vit_gelu_exact(float* x, unsigned int n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n) return;
    float v = x[idx];
    x[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
}

// Weightless RMSNorm (`perception_emb_norm`) in-place across `[n_tokens, dim]`.
// Grid: (n_tokens, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void mg_vit_rmsnorm_plain(float* x, unsigned int n_tokens, unsigned int dim, float eps) {
    __shared__ float part[256];
    unsigned int t = blockIdx.x;
    if (t >= n_tokens) return;
    float* row = x + (size_t)t * dim;
    float ss = 0.0f;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = row[d];
        ss += v * v;
    }
    part[threadIdx.x] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int i = 0; i < blockDim.x; ++i) total += part[i];
        part[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = part[0];
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        row[d] *= inv;
    }
}

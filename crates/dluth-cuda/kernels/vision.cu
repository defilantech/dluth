// Qwen4 Vision Transformer auxiliary kernels: patch-embed bias + bilinear pos_embed add,
// LayerNorm with bias, QKV split + bias + 2D axial RoPE, tiled bidirectional attention over
// packed segments, bias + residual add, and GELU (tanh approximation and exact).
//
// All seven linear projections (patch_embed, qkv, proj, fc1, fc2, merger.fc1, merger.fc2)
// reuse `bf16_tiles` / `matmat_bf16`. CPU reference: `dluth_kernels::vision`.

#include "common.cuh"

// Maximum head dimension supported by `vision_attend_seg` (4 floats per warp lane).
#define VISION_ATTN_DIM_MAX 128u
#define VISION_ATTN_BQ 8u
#define VISION_ATTN_BK 32u

// Adds `patch_embed` bias and 4-tap bilinearly interpolated `pos_embed` in-place to
// `x[n_patches, hidden]`. CPU reference: `vision::encode` stage 1.
extern "C" __global__ void vision_add_bias_pos_embed(float* x, const float* bias, const float* pos_embed,
                                                     const unsigned int* interp_idx, const float* interp_wts,
                                                     unsigned int n_patches, unsigned int hidden) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_patches * hidden;
    if (idx >= total) return;
    unsigned int p = (unsigned int)(idx / hidden);
    unsigned int d = (unsigned int)(idx % hidden);
    float v = x[idx] + bias[d];
    const unsigned int* ids = interp_idx + (size_t)p * 4;
    const float* wts = interp_wts + (size_t)p * 4;
    for (int tap = 0; tap < 4; ++tap) {
        v += wts[tap] * pos_embed[(size_t)ids[tap] * hidden + d];
    }
    x[idx] = v;
}

// Standard LayerNorm with weight and bias across `[n_tokens, dim]`: one 256-thread block per token.
// CPU reference: `vision::layernorm_into`.
extern "C" __global__ void vision_layernorm_f32(const float* x, const float* weight, const float* bias,
                                                float* out, unsigned int n_tokens, unsigned int dim,
                                                float eps) {
    __shared__ float part[256];
    unsigned int t = blockIdx.x;
    if (t >= n_tokens) return;
    const float* row = x + (size_t)t * dim;
    float* dst = out + (size_t)t * dim;

    float sum = 0.0f;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) sum += row[d];
    part[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int i = 0; i < blockDim.x; ++i) total += part[i];
        part[0] = total / (float)dim;
    }
    __syncthreads();
    float mean = part[0];

    float var_sum = 0.0f;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        float diff = row[d] - mean;
        var_sum += diff * diff;
    }
    part[threadIdx.x] = var_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int i = 0; i < blockDim.x; ++i) total += part[i];
        part[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = part[0];

    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        dst[d] = (row[d] - mean) * inv * weight[d] + bias[d];
    }
}

// Splits `qkv[n_tokens, 3 * hidden]` into Q, K, V `[n_tokens, hidden]`, adds `qkv_bias`, and
// applies axial 2D RoPE to Q and K using `pos_ids[n_tokens, 2]` (`[row, col]`).
// Grid: (heads, n_tokens, 1), Block: (128, 1, 1).
// CPU reference: `vision::vision_attention` + `vision::axial_2d_rope_inplace`.
extern "C" __global__ void vision_qkv_bias_rope(const float* qkv, const float* qkv_bias,
                                                const unsigned int* pos_ids, float* q_out, float* k_out,
                                                float* v_out, unsigned int n_tokens, unsigned int heads,
                                                unsigned int head_dim, float theta) {
    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    if (head >= heads || t >= n_tokens) return;
    unsigned int hidden = heads * head_dim;
    unsigned int half = head_dim / 2;
    unsigned int quarter = head_dim / 4;
    const float* row = qkv + (size_t)t * 3 * hidden;
    size_t h_off = (size_t)head * head_dim;
    size_t dst_off = (size_t)t * hidden + h_off;

    // Copy V with bias directly.
    for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        v_out[dst_off + d] = row[2 * hidden + h_off + d] + qkv_bias[2 * hidden + h_off + d];
    }

    // Rotate Q and K pairs `(j, j + half)`: j in [0, quarter) uses row (H), j in [quarter, half) uses col (W).
    unsigned int pos_h = pos_ids[(size_t)t * 2];
    unsigned int pos_w = pos_ids[(size_t)t * 2 + 1];
    float spatial_dim = (float)half;
    for (unsigned int j = threadIdx.x; j < half; j += blockDim.x) {
        unsigned int is_w = j >= quarter ? 1u : 0u;
        unsigned int k_idx = is_w ? (j - quarter) : j;
        float pos = (float)(is_w ? pos_w : pos_h);
        float freq = 1.0f / powf(theta, (float)(2 * k_idx) / spatial_dim);
        float angle = pos * freq;
        float sn = sinf(angle);
        float cs = cosf(angle);

        float qa = row[h_off + j] + qkv_bias[h_off + j];
        float qb = row[h_off + j + half] + qkv_bias[h_off + j + half];
        q_out[dst_off + j] = qa * cs - qb * sn;
        q_out[dst_off + j + half] = qa * sn + qb * cs;

        float ka = row[hidden + h_off + j] + qkv_bias[hidden + h_off + j];
        float kb = row[hidden + h_off + j + half] + qkv_bias[hidden + h_off + j + half];
        k_out[dst_off + j] = ka * cs - kb * sn;
        k_out[dst_off + j + half] = ka * sn + kb * cs;
    }
}

// Bidirectional multi-head attention over one packed segment `[seg_start, seg_end)` using
// online softmax and shared-memory K/V tiling.
// Grid: (heads, ceil(seg_len / VISION_ATTN_BQ), 1), Block: (VISION_ATTN_BQ * 32, 1, 1).
// Requires `head_dim <= VISION_ATTN_DIM_MAX`. CPU reference: `vision::vision_attention`.
extern "C" __global__ void vision_attend_seg(const float* q, const float* k, const float* v, float* out,
                                             unsigned int seg_start, unsigned int seg_end,
                                             unsigned int heads, unsigned int head_dim, float scale) {
    __shared__ float k_smem[VISION_ATTN_BK * VISION_ATTN_DIM_MAX];
    __shared__ float v_smem[VISION_ATTN_BK * VISION_ATTN_DIM_MAX];

    unsigned int head = blockIdx.x;
    unsigned int warp = threadIdx.x / 32;
    unsigned int lane = threadIdx.x % 32;
    unsigned int seg_len = seg_end - seg_start;
    unsigned int q_local = blockIdx.y * VISION_ATTN_BQ + warp;
    unsigned int q_idx = seg_start + q_local;
    bool valid_q = q_local < seg_len;

    unsigned int hidden = heads * head_dim;
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_q) {
        const float* qh = q + (size_t)q_idx * hidden + (size_t)head * head_dim;
        for (unsigned int r = 0; r < 4; ++r) {
            unsigned int d = lane + r * 32;
            if (d < head_dim) q_reg[r] = qh[d];
        }
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (unsigned int k_base = seg_start; k_base < seg_end; k_base += VISION_ATTN_BK) {
        unsigned int tile_k = seg_end - k_base;
        if (tile_k > VISION_ATTN_BK) tile_k = VISION_ATTN_BK;

        unsigned int total_tile = tile_k * head_dim;
        for (unsigned int e = threadIdx.x; e < total_tile; e += blockDim.x) {
            unsigned int tk = e / head_dim;
            unsigned int d = e % head_dim;
            size_t off = (size_t)(k_base + tk) * hidden + (size_t)head * head_dim + d;
            k_smem[e] = k[off];
            v_smem[e] = v[off];
        }
        __syncthreads();

        if (valid_q) {
            for (unsigned int tk = 0; tk < tile_k; ++tk) {
                const float* kh = k_smem + (size_t)tk * head_dim;
                const float* vh = v_smem + (size_t)tk * head_dim;
                float dot = 0.0f;
                for (unsigned int r = 0; r < 4; ++r) {
                    unsigned int d = lane + r * 32;
                    if (d < head_dim) dot += q_reg[r] * kh[d];
                }
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
                dot = __shfl_sync(0xffffffffu, dot, 0);

                float score = dot * scale;
                float new_max = fmaxf(running_max, score);
                float corr = expf(running_max - new_max);
                float w = expf(score - new_max);
                running_sum = running_sum * corr + w;
                running_max = new_max;
                for (unsigned int r = 0; r < 4; ++r) {
                    unsigned int d = lane + r * 32;
                    if (d < head_dim) acc[r] = acc[r] * corr + w * vh[d];
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv = running_sum > 0.0f ? (1.0f / running_sum) : 0.0f;
        float* dst = out + (size_t)q_idx * hidden + (size_t)head * head_dim;
        for (unsigned int r = 0; r < 4; ++r) {
            unsigned int d = lane + r * 32;
            if (d < head_dim) dst[d] = acc[r] * inv;
        }
    }
}

// Adds `bias[cols]` and `x[rows, cols]` into `residual[rows, cols]` in-place.
extern "C" __global__ void vision_add_bias_residual(float* residual, const float* x, const float* bias,
                                                    unsigned int rows, unsigned int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    residual[idx] += x[idx] + bias[idx % cols];
}

// Adds `bias[cols]` to `x[rows, cols]` in-place.
extern "C" __global__ void vision_add_bias(float* x, const float* bias, unsigned int rows,
                                           unsigned int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    x[idx] += bias[idx % cols];
}

// Adds `bias[cols]` and applies PyTorch's tanh-approximated GELU in-place to `x[rows, cols]`.
// CPU reference: `vision::gelu_pytorch_tanh`.
extern "C" __global__ void vision_bias_gelu_tanh(float* x, const float* bias, unsigned int rows,
                                                 unsigned int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    float v = x[idx] + bias[idx % cols];
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[idx] = 0.5f * v * (1.0f + tanhf(inner));
}

// Adds `bias[cols]` and applies exact erf GELU in-place to `x[rows, cols]`.
// CPU reference: `vision::gelu_exact`.
extern "C" __global__ void vision_bias_gelu_exact(float* x, const float* bias, unsigned int rows,
                                                  unsigned int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    float v = x[idx] + bias[idx % cols];
    x[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
}

__device__ __forceinline__ unsigned int vision_pack_bf16x2(float lo, float hi) {
    unsigned int r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void vision_mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3, unsigned int a0,
                                                         unsigned int a1, unsigned int a2, unsigned int a3,
                                                         unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// BF16 tensor-core bidirectional FlashAttention over one packed segment `[seg_start, seg_end)`
// specialized for `head_dim == 72` (Qwen4 ViT).
//
// Each 256-thread block covers `BM = 128` queries (8 warps x 16 rows) of one head and streams
// KV tiles of `BN = 32` tokens through `k_sh[32][88]` and transposed `v_sh[72][40]` (both
// bank-conflict-free for `m16n8k16` B-fragment loads). The `m16n8k16` output layout of
// `S = Q @ K^T` matches the A-fragment layout of `P @ V` one-for-one, so softmax weights are
// converted to BF16 and fed directly into `P @ V` in registers without touching shared memory.
//
// Grid: `(num_heads, ceil(seg_len / 128), 1)`, block: `(256, 1, 1)`.
// CPU reference: `vision::attend_segment` (in BF16 Q/K/V/P precision with FP32 accumulation).
extern "C" __global__ void vision_attend_seg_tc_d72(const float* q, const float* k, const float* v, float* out,
                                                    unsigned int seg_start, unsigned int seg_end,
                                                    unsigned int num_heads, float scale) {
    constexpr unsigned int D = 72u;
    constexpr unsigned int BM = 128u;
    constexpr unsigned int BN = 32u;

    __shared__ __align__(16) unsigned short k_sh[BN][88];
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

    // Load Q into MMA A-fragments once for the entire segment (5 k16 tiles covering 72 dims).
    unsigned int q_reg[5][4];
#pragma unroll
    for (unsigned int kt = 0; kt < 5u; ++kt) {
        unsigned int d_lo = kt * 16u + 2u * tin;
        unsigned int d_hi = d_lo + 8u;
        float a0_0 = (q_ptr0 && d_lo < D) ? q_ptr0[d_lo] : 0.0f;
        float a0_1 = (q_ptr0 && d_lo + 1u < D) ? q_ptr0[d_lo + 1u] : 0.0f;
        float a1_0 = (q_ptr1 && d_lo < D) ? q_ptr1[d_lo] : 0.0f;
        float a1_1 = (q_ptr1 && d_lo + 1u < D) ? q_ptr1[d_lo + 1u] : 0.0f;
        float a2_0 = (q_ptr0 && d_hi < D) ? q_ptr0[d_hi] : 0.0f;
        float a2_1 = (q_ptr0 && d_hi + 1u < D) ? q_ptr0[d_hi + 1u] : 0.0f;
        float a3_0 = (q_ptr1 && d_hi < D) ? q_ptr1[d_hi] : 0.0f;
        float a3_1 = (q_ptr1 && d_hi + 1u < D) ? q_ptr1[d_hi + 1u] : 0.0f;
        q_reg[kt][0] = vision_pack_bf16x2(a0_0, a0_1);
        q_reg[kt][1] = vision_pack_bf16x2(a1_0, a1_1);
        q_reg[kt][2] = vision_pack_bf16x2(a2_0, a2_1);
        q_reg[kt][3] = vision_pack_bf16x2(a3_0, a3_1);
    }

    float m0 = -INFINITY;
    float l0 = 0.0f;
    float m1 = -INFINITY;
    float l1 = 0.0f;
    float o_acc[9][4];
#pragma unroll
    for (unsigned int dt = 0; dt < 9u; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    for (unsigned int k_base = seg_start; k_base < seg_end; k_base += BN) {
        // Cooperatively stage K[32, 80] and V^T[72, 32] into shared memory as BF16.
        for (unsigned int idx = tid; idx < BN * 80u; idx += 256u) {
            unsigned int kr = idx / 80u;
            unsigned int d = idx % 80u;
            unsigned int k_tok = k_base + kr;
            unsigned short kval = 0u;
            if (k_tok < seg_end && d < D) {
                kval = bf16_nearest(k[(size_t)k_tok * token_stride + head_off + d]);
            }
            k_sh[kr][d] = kval;
        }
        for (unsigned int idx = tid; idx < BN * D; idx += 256u) {
            unsigned int kr = idx / D;
            unsigned int d = idx % D;
            unsigned int k_tok = k_base + kr;
            unsigned short vval = 0u;
            if (k_tok < seg_end) {
                vval = bf16_nearest(v[(size_t)k_tok * token_stride + head_off + d]);
            }
            v_sh[d][kr] = vval;
        }
        __syncthreads();

        // S = Q @ K^T: 16 rows x 32 cols (4 n8 tiles).
        float s_acc[4][4];
#pragma unroll
        for (unsigned int nt = 0; nt < 4u; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
#pragma unroll
        for (unsigned int kt = 0; kt < 5u; ++kt) {
            unsigned int k_off0 = kt * 16u + 2u * tin;
            unsigned int k_off1 = k_off0 + 8u;
#pragma unroll
            for (unsigned int nt = 0; nt < 4u; ++nt) {
                unsigned int k_row = nt * 8u + group;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&k_sh[k_row][k_off0]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&k_sh[k_row][k_off1]);
                vision_mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3], q_reg[kt][0],
                                         q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
            }
        }

        // Scale, mask out-of-bounds KV columns, and compute tile row maxima across the 4 threads per group.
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
        for (unsigned int dt = 0; dt < 9u; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        // Exponentiate scores into P, update row sums, and pack directly into MMA A-fragments.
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
        p_a[0][0] = vision_pack_bf16x2(p_val[0][0], p_val[0][1]);
        p_a[0][1] = vision_pack_bf16x2(p_val[0][2], p_val[0][3]);
        p_a[0][2] = vision_pack_bf16x2(p_val[1][0], p_val[1][1]);
        p_a[0][3] = vision_pack_bf16x2(p_val[1][2], p_val[1][3]);
        p_a[1][0] = vision_pack_bf16x2(p_val[2][0], p_val[2][1]);
        p_a[1][1] = vision_pack_bf16x2(p_val[2][2], p_val[2][3]);
        p_a[1][2] = vision_pack_bf16x2(p_val[3][0], p_val[3][1]);
        p_a[1][3] = vision_pack_bf16x2(p_val[3][2], p_val[3][3]);

        // O += P @ V: 16 rows x 72 cols (9 exact n8 tiles, 2 k16 steps).
#pragma unroll
        for (unsigned int kp = 0; kp < 2u; ++kp) {
            unsigned int v_off0 = kp * 16u + 2u * tin;
            unsigned int v_off1 = v_off0 + 8u;
#pragma unroll
            for (unsigned int dt = 0; dt < 9u; ++dt) {
                unsigned int d_row = dt * 8u + group;
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][v_off0]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&v_sh[d_row][v_off1]);
                vision_mma_m16n8k16_bf16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3], p_a[kp][0], p_a[kp][1],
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
        for (unsigned int dt = 0; dt < 9u; ++dt) {
            unsigned int d = dt * 8u + 2u * tin;
            dst0[d] = o_acc[dt][0] * inv0;
            dst0[d + 1u] = o_acc[dt][1] * inv0;
        }
    }
    if (q_row1 < seg_end) {
        float* dst1 = out + (size_t)q_row1 * token_stride + head_off;
#pragma unroll
        for (unsigned int dt = 0; dt < 9u; ++dt) {
            unsigned int d = dt * 8u + 2u * tin;
            dst1[d] = o_acc[dt][2] * inv1;
            dst1[d + 1u] = o_acc[dt][3] * inv1;
        }
    }
}

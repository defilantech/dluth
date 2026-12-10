// Qwen4 GPU-side softmax top-k router and ModelOpt NVFP4 routed mixture-of-experts decode
// kernels. Every sum is f32 and matches the CPU references `dluth_kernels::router::softmax_topk`
// and `dluth_kernels::moe::step_nvfp4`.

#include <cuda_fp16.h>

#define MAX_ROUTER_EXPERTS 1024
#define MAX_ROUTER_TOPK 64

// Native Blackwell (sm_121a) hardware E2M1 FP4x8 -> 4x float2 decode (zero shared memory,
// zero bank conflicts, exact bit-for-bit match to the 16-entry E2M1 table).
__device__ __forceinline__ void decode_e2m1x8(unsigned int word, float2& p0, float2& p1, float2& p2, float2& p3) {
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

// Native Blackwell (sm_121a) hardware E4M3 FP8x2 -> float2 decode (exact for all finite E4M3).
__device__ __forceinline__ float2 decode_e4m3x2(unsigned char a, unsigned char b) {
    unsigned short packed = (unsigned short)a | ((unsigned short)b << 8);
    unsigned int h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// Chooses `top_k` experts from `logits[t * experts .. (t+1) * experts]` on the device for each
// token `t = blockIdx.x` with Qwen4's rule: softmax over every expert, highest `top_k`
// probabilities (ties go to the lower index), sorted in ascending expert order, renormalized
// to sum to one. Writes `out_tokens[t * top_k + s] = t`.
// Launched with `(batch, 1, 1)` blocks of 256 threads.
extern "C" __global__ void router_softmax_topk(const float* logits, unsigned int* out_tokens, unsigned int* out_ids,
                                               float* out_weights, unsigned int experts, unsigned int top_k) {
    __shared__ float probs[MAX_ROUTER_EXPERTS];
    __shared__ float warp_p[8];
    __shared__ unsigned int warp_i[8];
    __shared__ unsigned int picked[MAX_ROUTER_TOPK];
    __shared__ float picked_p[MAX_ROUTER_TOPK];
    __shared__ float shared_scalar;
    __shared__ unsigned int shared_winner;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int t = blockIdx.x;
    const float* row_logits = logits + (size_t)t * experts;

    // 1. Parallel max via warp shuffles + 8-warp reduction.
    float local_max = -3.402823466e+38f;
    for (unsigned int i = tid; i < experts; i += 256u) {
        float v = row_logits[i];
        if (v > local_max) local_max = v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, local_max, offset);
        if (other > local_max) local_max = other;
    }
    if (lane == 0) warp_p[warp] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = warp_p[0];
        for (unsigned int w = 1; w < 8; ++w) {
            if (warp_p[w] > m) m = warp_p[w];
        }
        shared_scalar = m;
    }
    __syncthreads();
    float max_val = shared_scalar;

    // 2. Exponentials and sum. When `experts <= 256`, keep each thread's probability in a register.
    float local_sum = 0.0f;
    float reg_p = -1.0f;
    if (experts <= 256u) {
        if (tid < experts) {
            float e = expf(row_logits[tid] - max_val);
            reg_p = e;
            local_sum = e;
        }
    } else {
        for (unsigned int i = tid; i < experts; i += 256u) {
            float e = expf(row_logits[i] - max_val);
            probs[i] = e;
            local_sum += e;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
    if (lane == 0) warp_p[warp] = local_sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (unsigned int w = 0; w < 8; ++w) s += warp_p[w];
        shared_scalar = s;
    }
    __syncthreads();
    float inv_total = 1.0f / shared_scalar;

    if (experts <= 256u) {
        if (tid < experts) reg_p *= inv_total;
    } else {
        for (unsigned int i = tid; i < experts; i += 256u) probs[i] *= inv_total;
        __syncthreads();
    }

    // 3. Parallel top-k selection with warp shuffles (ties break to the lower expert index).
    for (unsigned int s = 0; s < top_k; ++s) {
        float best_p = -1.0f;
        unsigned int best_i = 0xffffffffu;
        if (experts <= 256u) {
            if (tid < experts) {
                best_p = reg_p;
                best_i = tid;
            }
        } else {
            for (unsigned int i = tid; i < experts; i += 256u) {
                float p = probs[i];
                if (p > best_p) {
                    best_p = p;
                    best_i = i;
                }
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            float pb = __shfl_xor_sync(0xffffffffu, best_p, offset);
            unsigned int ib = __shfl_xor_sync(0xffffffffu, best_i, offset);
            if (pb > best_p || (pb == best_p && ib < best_i)) {
                best_p = pb;
                best_i = ib;
            }
        }
        if (lane == 0) {
            warp_p[warp] = best_p;
            warp_i[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float wp = warp_p[0];
            unsigned int wi = warp_i[0];
            for (unsigned int w = 1; w < 8; ++w) {
                float pb = warp_p[w];
                unsigned int ib = warp_i[w];
                if (pb > wp || (pb == wp && ib < wi)) {
                    wp = pb;
                    wi = ib;
                }
            }
            picked[s] = wi;
            picked_p[s] = wp;
            shared_winner = wi;
            if (experts > 256u) probs[wi] = -2.0f;
        }
        __syncthreads();
        if (experts <= 256u && tid == shared_winner) reg_p = -2.0f;
    }

    if (tid == 0) {
        // Sort ascending by expert index to match `router::softmax_topk`.
        for (unsigned int i = 1; i < top_k; ++i) {
            unsigned int key_id = picked[i];
            float key_p = picked_p[i];
            int j = (int)i - 1;
            while (j >= 0 && picked[j] > key_id) {
                picked[j + 1] = picked[j];
                picked_p[j + 1] = picked_p[j];
                --j;
            }
            picked[j + 1] = key_id;
            picked_p[j + 1] = key_p;
        }
        float chosen_sum = 0.0f;
        for (unsigned int s = 0; s < top_k; ++s) chosen_sum += picked_p[s];
        size_t base = (size_t)t * top_k;
        for (unsigned int s = 0; s < top_k; ++s) {
            out_tokens[base + s] = t;
            out_ids[base + s] = picked[s];
            out_weights[base + s] = picked_p[s] / chosen_sum;
        }
    }
}

// NVFP4 gate and up projections for `batch` tokens and their `top_k` chosen experts, fused with
// SiLU using native sm_121a FP4/FP8 decode instructions (zero shared memory / LUT bank conflicts):
//     gated[t * top_k + m][r] = silu(gate_scale2[e] * (W_gate[e][r] . x[t]))
//                             * (up_scale2[e] * (W_up[e][r] . x[t]))
// `cols` is a multiple of 16; `x` is 16-byte aligned; every expert's code buffer is 8-byte aligned.
// Launched with (blocks(intermediate), top_k, batch), blockDim = (256, 1, 1).
extern "C" __global__ void moe_nvfp4_gate_up_swiglu(const unsigned char* gate_codes, const unsigned char* gate_scales,
                                                    const float* gate_scale2, const unsigned char* up_codes,
                                                    const unsigned char* up_scales, const float* up_scale2,
                                                    const float* e4m3, const float2* pairs, const float* x,
                                                    const unsigned int* expert_ids, float* gated,
                                                    unsigned int intermediate, unsigned int cols, unsigned int top_k,
                                                    unsigned int segs) {
    (void)e4m3;
    (void)pairs;
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    unsigned int m = blockIdx.y;
    unsigned int t = blockIdx.z;
    unsigned int slot = t * top_k + m;
    unsigned int e = expert_ids[slot];
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (row < intermediate) {
        unsigned int blocks = cols / 16;
        size_t expert_code_stride = (size_t)intermediate * (cols / 2);
        size_t expert_scale_stride = (size_t)intermediate * blocks;
        const uint2* gc = reinterpret_cast<const uint2*>(
            gate_codes + (size_t)e * expert_code_stride + (size_t)row * (cols / 2));
        const unsigned char* gs = gate_scales + (size_t)e * expert_scale_stride + (size_t)row * blocks;
        const uint2* uc = reinterpret_cast<const uint2*>(
            up_codes + (size_t)e * expert_code_stride + (size_t)row * (cols / 2));
        const unsigned char* us = up_scales + (size_t)e * expert_scale_stride + (size_t)row * blocks;
        const float* xt = x + (size_t)t * cols;
        for (unsigned int k = seg; k < blocks; k += segs) {
            const float4* xb = reinterpret_cast<const float4*>(xt + 16 * k);
            float4 f0 = xb[0];
            float4 f1 = xb[1];
            float4 f2 = xb[2];
            float4 f3 = xb[3];
            float2 sc = decode_e4m3x2(gs[k], us[k]);

            uint2 gbits = gc[k];
            float2 gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7;
            decode_e2m1x8(gbits.x, gw0, gw1, gw2, gw3);
            decode_e2m1x8(gbits.y, gw4, gw5, gw6, gw7);
            float pg = (gw0.x * f0.x + gw0.y * f0.y + gw1.x * f0.z + gw1.y * f0.w)
                     + (gw2.x * f1.x + gw2.y * f1.y + gw3.x * f1.z + gw3.y * f1.w)
                     + (gw4.x * f2.x + gw4.y * f2.y + gw5.x * f2.z + gw5.y * f2.w)
                     + (gw6.x * f3.x + gw6.y * f3.y + gw7.x * f3.z + gw7.y * f3.w);
            acc_g += pg * sc.x;

            uint2 ubits = uc[k];
            float2 uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7;
            decode_e2m1x8(ubits.x, uw0, uw1, uw2, uw3);
            decode_e2m1x8(ubits.y, uw4, uw5, uw6, uw7);
            float pu = (uw0.x * f0.x + uw0.y * f0.y + uw1.x * f0.z + uw1.y * f0.w)
                     + (uw2.x * f1.x + uw2.y * f1.y + uw3.x * f1.z + uw3.y * f1.w)
                     + (uw4.x * f2.x + uw4.y * f2.y + uw5.x * f2.z + uw5.y * f2.w)
                     + (uw6.x * f3.x + uw6.y * f3.y + uw7.x * f3.z + uw7.y * f3.w);
            acc_u += pu * sc.y;
        }
    }
    for (unsigned int offset = segs / 2; offset > 0; offset /= 2) {
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, offset);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, offset);
    }
    if (seg == 0 && row < intermediate) {
        float g = acc_g * gate_scale2[e];
        float u = acc_u * up_scale2[e];
        gated[(size_t)slot * intermediate + row] = (g / (1.0f + expf(-g))) * u;
    }
}

// NVFP4 down projections for `batch` tokens and their `top_k` chosen experts, weighted and summed:
//     out[t][r] = sum over j of expert_weights[t*top_k + j] * (down_scale2[e] * (W_down[e][r] . gated[t*top_k + j]))
// `cols` (intermediate) is a multiple of 16.
// Launched with (blocks(rows), batch, 1), blockDim = (256, 1, 1).
extern "C" __global__ void moe_nvfp4_down_sum(const unsigned char* down_codes, const unsigned char* down_scales,
                                              const float* down_scale2, const float* e4m3, const float2* pairs,
                                              const float* gated, const unsigned int* expert_ids,
                                              const float* expert_weights, float* out, unsigned int rows,
                                              unsigned int cols, unsigned int top_k, unsigned int segs) {
    (void)e4m3;
    (void)pairs;
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    unsigned int t = blockIdx.y;
    unsigned int blocks = cols / 16;
    size_t expert_code_stride = (size_t)rows * (cols / 2);
    size_t expert_scale_stride = (size_t)rows * blocks;
    float local_total = 0.0f;
    unsigned int base_slot = t * top_k;
    for (unsigned int j = 0; j < top_k; ++j) {
        unsigned int slot = base_slot + j;
        unsigned int e = expert_ids[slot];
        float acc = 0.0f;
        if (row < rows) {
            const uint2* dc = reinterpret_cast<const uint2*>(
                down_codes + (size_t)e * expert_code_stride + (size_t)row * (cols / 2));
            const unsigned char* ds = down_scales + (size_t)e * expert_scale_stride + (size_t)row * blocks;
            const float* gv = gated + (size_t)slot * cols;
            for (unsigned int k = seg; k < blocks; k += segs) {
                const float4* gb = reinterpret_cast<const float4*>(gv + 16 * k);
                float4 f0 = gb[0];
                float4 f1 = gb[1];
                float4 f2 = gb[2];
                float4 f3 = gb[3];
                uint2 dbits = dc[k];
                float2 dw0, dw1, dw2, dw3, dw4, dw5, dw6, dw7;
                decode_e2m1x8(dbits.x, dw0, dw1, dw2, dw3);
                decode_e2m1x8(dbits.y, dw4, dw5, dw6, dw7);
                float p = (dw0.x * f0.x + dw0.y * f0.y + dw1.x * f0.z + dw1.y * f0.w)
                        + (dw2.x * f1.x + dw2.y * f1.y + dw3.x * f1.z + dw3.y * f1.w)
                        + (dw4.x * f2.x + dw4.y * f2.y + dw5.x * f2.z + dw5.y * f2.w)
                        + (dw6.x * f3.x + dw6.y * f3.y + dw7.x * f3.z + dw7.y * f3.w);
                acc += p * decode_e4m3x2(ds[k], 0).x;
            }
            local_total += (expert_weights[slot] * down_scale2[e]) * acc;
        }
    }
    for (unsigned int offset = segs / 2; offset > 0; offset /= 2)
        local_total += __shfl_xor_sync(0xffffffffu, local_total, offset);
    if (seg == 0 && row < rows) out[(size_t)t * rows + row] = local_total;
}

// Grouped NVFP4 prefill: each job holds one expert and up to NVFP4_GROUP_VECTORS tokens that
// selected it, so each 16-weight NVFP4 block is read and decoded once for the whole group.
// Job layout (NVFP4_JOB_WORDS = 18 u32 words):
//   [0] = expert_id, [1] = count (1..=8), [2..10] = token_ids, [10..18] = output slot_ids.
#define NVFP4_GROUP_VECTORS 8
#define NVFP4_JOB_WORDS (2 + 2 * NVFP4_GROUP_VECTORS)

extern "C" __global__ void moe_nvfp4_gate_up_jobs(const unsigned char* gate_codes, const unsigned char* gate_scales,
                                                  const float* gate_scale2, const unsigned char* up_codes,
                                                  const unsigned char* up_scales, const float* up_scale2,
                                                  const float* e4m3, const float2* pairs, const float* x,
                                                  const unsigned int* jobs, float* gated, unsigned int intermediate,
                                                  unsigned int cols, unsigned int n_jobs, unsigned int segs) {
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long group = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    unsigned long long job = group / intermediate;
    unsigned int row = (unsigned int)(group % intermediate);
    float acc_g[NVFP4_GROUP_VECTORS];
    float acc_u[NVFP4_GROUP_VECTORS];
    for (int v = 0; v < NVFP4_GROUP_VECTORS; ++v) {
        acc_g[v] = 0.0f;
        acc_u[v] = 0.0f;
    }
    bool live = job < n_jobs;
    const unsigned int* rec = jobs + (live ? job : 0) * NVFP4_JOB_WORDS;
    unsigned int e = live ? rec[0] : 0u;
    unsigned int count = live ? rec[1] : 0u;
    if (live) {
        unsigned int blocks = cols / 16;
        size_t expert_code_stride = (size_t)intermediate * (cols / 2);
        size_t expert_scale_stride = (size_t)intermediate * blocks;
        const unsigned long long* gc = reinterpret_cast<const unsigned long long*>(
            gate_codes + (size_t)e * expert_code_stride + (size_t)row * (cols / 2));
        const unsigned char* gs = gate_scales + (size_t)e * expert_scale_stride + (size_t)row * blocks;
        const unsigned long long* uc = reinterpret_cast<const unsigned long long*>(
            up_codes + (size_t)e * expert_code_stride + (size_t)row * (cols / 2));
        const unsigned char* us = up_scales + (size_t)e * expert_scale_stride + (size_t)row * blocks;
        for (unsigned int k = seg; k < blocks; k += segs) {
            unsigned long long gbits = gc[k];
            float2 w[8];
            for (int q = 0; q < 8; ++q) w[q] = pairs[(unsigned int)(gbits >> (8 * q)) & 255u];
            float gscale = e4m3[gs[k]];
            for (unsigned int v = 0; v < count; ++v) {
                const float4* xb = reinterpret_cast<const float4*>(x + (size_t)rec[2 + v] * cols + 16 * k);
                float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
                float pg = (w[0].x * f0.x + w[0].y * f0.y + w[1].x * f0.z + w[1].y * f0.w)
                         + (w[2].x * f1.x + w[2].y * f1.y + w[3].x * f1.z + w[3].y * f1.w)
                         + (w[4].x * f2.x + w[4].y * f2.y + w[5].x * f2.z + w[5].y * f2.w)
                         + (w[6].x * f3.x + w[6].y * f3.y + w[7].x * f3.z + w[7].y * f3.w);
                acc_g[v] += pg * gscale;
            }
            unsigned long long ubits = uc[k];
            for (int q = 0; q < 8; ++q) w[q] = pairs[(unsigned int)(ubits >> (8 * q)) & 255u];
            float uscale = e4m3[us[k]];
            for (unsigned int v = 0; v < count; ++v) {
                const float4* xb = reinterpret_cast<const float4*>(x + (size_t)rec[2 + v] * cols + 16 * k);
                float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
                float pu = (w[0].x * f0.x + w[0].y * f0.y + w[1].x * f0.z + w[1].y * f0.w)
                         + (w[2].x * f1.x + w[2].y * f1.y + w[3].x * f1.z + w[3].y * f1.w)
                         + (w[4].x * f2.x + w[4].y * f2.y + w[5].x * f2.z + w[5].y * f2.w)
                         + (w[6].x * f3.x + w[6].y * f3.y + w[7].x * f3.z + w[7].y * f3.w);
                acc_u[v] += pu * uscale;
            }
        }
    }
    for (unsigned int offset = segs / 2; offset > 0; offset /= 2) {
        for (int v = 0; v < NVFP4_GROUP_VECTORS; ++v) {
            acc_g[v] += __shfl_xor_sync(0xffffffffu, acc_g[v], offset);
            acc_u[v] += __shfl_xor_sync(0xffffffffu, acc_u[v], offset);
        }
    }
    if (live && seg == 0) {
        float gs2 = gate_scale2[e];
        float us2 = up_scale2[e];
        for (unsigned int v = 0; v < count; ++v) {
            float g = acc_g[v] * gs2;
            float u = acc_u[v] * us2;
            gated[(size_t)rec[10 + v] * intermediate + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

extern "C" __global__ void moe_nvfp4_down_jobs(const unsigned char* down_codes, const unsigned char* down_scales,
                                               const float* down_scale2, const float* e4m3, const float2* pairs,
                                               const float* gated, const unsigned int* jobs, float* down_out,
                                               unsigned int rows, unsigned int cols, unsigned int n_jobs,
                                               unsigned int segs) {
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long group = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    unsigned long long job = group / rows;
    unsigned int row = (unsigned int)(group % rows);
    float acc[NVFP4_GROUP_VECTORS];
    for (int v = 0; v < NVFP4_GROUP_VECTORS; ++v) acc[v] = 0.0f;
    bool live = job < n_jobs;
    const unsigned int* rec = jobs + (live ? job : 0) * NVFP4_JOB_WORDS;
    unsigned int e = live ? rec[0] : 0u;
    unsigned int count = live ? rec[1] : 0u;
    if (live) {
        unsigned int blocks = cols / 16;
        size_t expert_code_stride = (size_t)rows * (cols / 2);
        size_t expert_scale_stride = (size_t)rows * blocks;
        const unsigned long long* dc = reinterpret_cast<const unsigned long long*>(
            down_codes + (size_t)e * expert_code_stride + (size_t)row * (cols / 2));
        const unsigned char* ds = down_scales + (size_t)e * expert_scale_stride + (size_t)row * blocks;
        for (unsigned int k = seg; k < blocks; k += segs) {
            unsigned long long dbits = dc[k];
            float2 w[8];
            for (int q = 0; q < 8; ++q) w[q] = pairs[(unsigned int)(dbits >> (8 * q)) & 255u];
            float dscale = e4m3[ds[k]];
            for (unsigned int v = 0; v < count; ++v) {
                const float4* gb = reinterpret_cast<const float4*>(gated + (size_t)rec[10 + v] * cols + 16 * k);
                float4 f0 = gb[0], f1 = gb[1], f2 = gb[2], f3 = gb[3];
                float p = (w[0].x * f0.x + w[0].y * f0.y + w[1].x * f0.z + w[1].y * f0.w)
                        + (w[2].x * f1.x + w[2].y * f1.y + w[3].x * f1.z + w[3].y * f1.w)
                        + (w[4].x * f2.x + w[4].y * f2.y + w[5].x * f2.z + w[5].y * f2.w)
                        + (w[6].x * f3.x + w[6].y * f3.y + w[7].x * f3.z + w[7].y * f3.w);
                acc[v] += p * dscale;
            }
        }
    }
    for (unsigned int offset = segs / 2; offset > 0; offset /= 2) {
        for (int v = 0; v < NVFP4_GROUP_VECTORS; ++v) acc[v] += __shfl_xor_sync(0xffffffffu, acc[v], offset);
    }
    if (live && seg == 0) {
        float ds2 = down_scale2[e];
        for (unsigned int v = 0; v < count; ++v) down_out[(size_t)rec[10 + v] * rows + row] = acc[v] * ds2;
    }
}

// Deterministic weighted sum of each token's `top_k` expert down projections.
// Grid: (rows.div_ceil(256), batch, 1), block: (256, 1, 1).
extern "C" __global__ void moe_nvfp4_weighted_reduce(const float* down_out, const float* weights, float* out,
                                                     unsigned int rows, unsigned int top_k) {
    unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = blockIdx.y;
    if (r >= rows) return;
    float total = 0.0f;
    for (unsigned int s = 0; s < top_k; ++s) {
        total += weights[(size_t)t * top_k + s] * down_out[((size_t)t * top_k + s) * rows + r];
    }
    out[(size_t)t * rows + r] = total;
}

// --- Blackwell sm_121a native block-scaled NVFP4 MMA routed expert prefill ---

#define NVFP4_MMA_VECTORS 16
#define NVFP4_MMA_JOB_WORDS (2 + 2 * NVFP4_MMA_VECTORS)

// Rounds a non-negative float to unsigned E4M3FN (0x00..0x7e, max finite 448.0).
__device__ __forceinline__ unsigned char nvfp4_f32_to_ue4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7eu;
    if (v < (1.0f / 64.0f)) {
        unsigned int m = (unsigned int)__float2uint_rn(v * 512.0f);
        if (m >= 8u) return 0x08u;
        return (unsigned char)m;
    }
    unsigned int bits = __float_as_uint(v);
    int exp = (int)((bits >> 23) & 0xffu) - 127;
    unsigned int mant23 = bits & 0x7fffffu;
    unsigned int rem = mant23 & 0xfffffu;
    unsigned int m3 = mant23 >> 20;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) m3 += 1u;
    if (m3 == 8u) {
        m3 = 0u;
        exp += 1;
    }
    unsigned int e4 = (unsigned int)(exp + 7);
    if (e4 >= 15u && m3 >= 7u) return 0x7eu;
    return (unsigned char)((e4 << 3) | m3);
}

// Rounds a float to a 4-bit E2M1 nibble (round-to-nearest-even) and returns both code and value.
__device__ __forceinline__ unsigned char nvfp4_f32_to_e2m1(float v, float* out_val) {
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

// Dynamically quantizes `n_vecs` activation vectors of `cols` floats (multiple of 64) into
// 3-piece, 2-scale residual per-16-element NVFP4:
//   - Piece 0 uses `g0 = max(|x|) / (6 * 448)`, capturing outliers and coarse magnitudes.
//   - Pieces 1 & 2 share `g1 = max(|x - q0|) / (6 * 448)`, zooming into small blocks even in
//     the presence of massive outlier channels.
// Layout: `codes` is `[3, n_vecs, cols/2]`, `scales` is `[3, n_vecs, cols/16]`,
// `global_scales` is `[n_vecs, 2]` (`[2*v + 0] = g0`, `[2*v + 1] = g1`).
// Grid: (n_vecs, 1, 1), block: (256, 1, 1).
#define NVFP4_ACT_PIECES 3

extern "C" __global__ void moe_nvfp4_quantize_acts(const float* x, const float* e4m3, unsigned char* codes,
                                                   unsigned char* scales, float* global_scales, unsigned int n_vecs,
                                                   unsigned int cols) {
    __shared__ float smax[8];
    unsigned int v = blockIdx.x;
    if (v >= n_vecs) return;
    const float* xv = x + (size_t)v * cols;
    float local_max = 0.0f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        float a = fabsf(xv[c]);
        if (a > local_max) local_max = a;
    }
    for (int o = 16; o > 0; o >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, local_max, o);
        if (other > local_max) local_max = other;
    }
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (smax[w] > m) m = smax[w];
        }
        float g0 = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 1.0f;
        smax[0] = g0;
        global_scales[2 * (size_t)v] = g0;
    }
    __syncthreads();
    float g0 = smax[0];
    unsigned int blocks = cols / 16;
    size_t piece_code_stride = (size_t)n_vecs * (cols / 2);
    size_t piece_scale_stride = (size_t)n_vecs * blocks;

    // Pass 1: quantize piece 0 with `g0` and find `m1 = max(|x - q0|)` across the vector.
    float local_rmax = 0.0f;
    for (unsigned int b = threadIdx.x; b < blocks; b += blockDim.x) {
        const float4* xb = reinterpret_cast<const float4*>(xv + 16 * b);
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float vals[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                          f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(vals[i]);
            if (a > bmax) bmax = a;
        }
        unsigned char sb0_byte = nvfp4_f32_to_ue4m3(bmax / (6.0f * g0));
        scales[(size_t)v * blocks + b] = sb0_byte;
        float sb0 = e4m3[sb0_byte] * g0;
        float inv0 = (sb0 > 0.0f) ? (1.0f / sb0) : 0.0f;
        unsigned long long packed0 = 0ull;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float q0, q1;
            unsigned int lo = nvfp4_f32_to_e2m1(vals[2 * i] * inv0, &q0);
            unsigned int hi = nvfp4_f32_to_e2m1(vals[2 * i + 1] * inv0, &q1);
            packed0 |= ((unsigned long long)((hi << 4) | lo)) << (8 * i);
            float a0 = fabsf(vals[2 * i] - q0 * sb0);
            float a1 = fabsf(vals[2 * i + 1] - q1 * sb0);
            if (a0 > local_rmax) local_rmax = a0;
            if (a1 > local_rmax) local_rmax = a1;
        }
        reinterpret_cast<unsigned long long*>(codes + (size_t)v * (cols / 2))[b] = packed0;
    }
    for (int o = 16; o > 0; o >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, local_rmax, o);
        if (other > local_rmax) local_rmax = other;
    }
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = local_rmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m1 = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (smax[w] > m1) m1 = smax[w];
        }
        float g1 = (m1 > 0.0f) ? (m1 / (6.0f * 448.0f)) : 1.0f;
        smax[0] = g1;
        global_scales[2 * (size_t)v + 1] = g1;
    }
    __syncthreads();
    float g1 = smax[0];

    // Pass 2: quantize residuals `x - q0` into pieces 1 and 2 using `g1`.
    for (unsigned int b = threadIdx.x; b < blocks; b += blockDim.x) {
        const float4* xb = reinterpret_cast<const float4*>(xv + 16 * b);
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float res[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                         f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float sb0 = e4m3[scales[(size_t)v * blocks + b]] * g0;
        unsigned long long packed0 = reinterpret_cast<const unsigned long long*>(codes + (size_t)v * (cols / 2))[b];
        const float e2m1_lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int byte = (unsigned int)(packed0 >> (8 * i)) & 0xffu;
            unsigned int lo = byte & 0xfu;
            unsigned int hi = byte >> 4;
            float q0 = (lo & 8u) ? -e2m1_lut[lo & 7u] : e2m1_lut[lo & 7u];
            float q1 = (hi & 8u) ? -e2m1_lut[hi & 7u] : e2m1_lut[hi & 7u];
            res[2 * i] -= q0 * sb0;
            res[2 * i + 1] -= q1 * sb0;
        }
#pragma unroll
        for (int p = 1; p < NVFP4_ACT_PIECES; ++p) {
            float bmax = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float a = fabsf(res[i]);
                if (a > bmax) bmax = a;
            }
            unsigned char sb_byte = nvfp4_f32_to_ue4m3(bmax / (6.0f * g1));
            scales[(size_t)p * piece_scale_stride + (size_t)v * blocks + b] = sb_byte;
            float sb = e4m3[sb_byte] * g1;
            float inv = (sb > 0.0f) ? (1.0f / sb) : 0.0f;
            unsigned long long packed = 0ull;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float q0, q1;
                unsigned int lo = nvfp4_f32_to_e2m1(res[2 * i] * inv, &q0);
                unsigned int hi = nvfp4_f32_to_e2m1(res[2 * i + 1] * inv, &q1);
                packed |= ((unsigned long long)((hi << 4) | lo)) << (8 * i);
                res[2 * i] -= q0 * sb;
                res[2 * i + 1] -= q1 * sb;
            }
            reinterpret_cast<unsigned long long*>(
                codes + (size_t)p * piece_code_stride + (size_t)v * (cols / 2))[b] = packed;
        }
    }
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(float& d0, float& d1, float& d2, float& d3, unsigned int a0,
                                                   unsigned int a1, unsigned int a2, unsigned int a3, unsigned int b0,
                                                   unsigned int b1, unsigned int sa, unsigned int sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// Native sm_121a NVFP4 block-scaled MMA gate+up+SwiGLU for grouped prefill jobs (up to 16 tokens/job)
// using 3-piece, 2-scale residual activation quantization while reading weights once.
// Requires `intermediate % 16 == 0` and `cols % 64 == 0`.
// Grid: ((n_jobs * (intermediate / 16)).div_ceil(4), 1, 1), block: (128, 1, 1).
extern "C" __global__ void moe_nvfp4_gate_up_mma(const unsigned char* gate_codes, const unsigned char* gate_scales,
                                                 const float* gate_scale2, const unsigned char* up_codes,
                                                 const unsigned char* up_scales, const float* up_scale2,
                                                 const unsigned char* act_codes, const unsigned char* act_scales,
                                                 const float* act_gscales, const unsigned int* jobs, float* gated,
                                                 unsigned int intermediate, unsigned int cols, unsigned int n_vecs,
                                                 unsigned int n_jobs, const unsigned int* d_num_jobs) {
    unsigned long long warp = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int strips = intermediate >> 4;
    unsigned long long job = warp / strips;
    unsigned int total_jobs = d_num_jobs ? *d_num_jobs : n_jobs;
    if (job >= total_jobs) return;
    unsigned int strip = (unsigned int)(warp % strips);
    unsigned int lane = threadIdx.x & 31;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3;

    const unsigned int* rec = jobs + job * NVFP4_MMA_JOB_WORDS;
    unsigned int e = rec[0];
    unsigned int count = rec[1];
    unsigned int row0 = strip * 16 + g;
    unsigned int row1 = row0 + 8;

    size_t code_row_stride = cols / 2;
    size_t scale_row_stride = cols / 16;
    size_t expert_code_stride = (size_t)intermediate * code_row_stride;
    size_t expert_scale_stride = (size_t)intermediate * scale_row_stride;
    size_t piece_code_stride = (size_t)n_vecs * code_row_stride;
    size_t piece_scale_stride = (size_t)n_vecs * scale_row_stride;

    const unsigned char* gc0 = gate_codes + (size_t)e * expert_code_stride + (size_t)row0 * code_row_stride;
    const unsigned char* gc1 = gc0 + 8 * code_row_stride;
    const unsigned char* gs0 = gate_scales + (size_t)e * expert_scale_stride + (size_t)row0 * scale_row_stride;
    const unsigned char* gs1 = gs0 + 8 * scale_row_stride;

    const unsigned char* uc0 = up_codes + (size_t)e * expert_code_stride + (size_t)row0 * code_row_stride;
    const unsigned char* uc1 = uc0 + 8 * code_row_stride;
    const unsigned char* us0 = up_scales + (size_t)e * expert_scale_stride + (size_t)row0 * scale_row_stride;
    const unsigned char* us1 = us0 + 8 * scale_row_stride;

    bool has_b0 = g < count;
    unsigned int tok0 = has_b0 ? rec[2 + g] : 0u;
    const unsigned char* ac0 = act_codes + (size_t)tok0 * code_row_stride;
    const unsigned char* as0 = act_scales + (size_t)tok0 * scale_row_stride;

    bool has_tile1 = count > 8;
    bool has_b1 = (8 + g) < count;
    unsigned int tok1 = has_b1 ? rec[2 + 8 + g] : 0u;
    const unsigned char* ac1 = act_codes + (size_t)tok1 * code_row_stride;
    const unsigned char* as1 = act_scales + (size_t)tok1 * scale_row_stride;

    float dg0_hi0 = 0.0f, dg0_hi1 = 0.0f, dg0_hi2 = 0.0f, dg0_hi3 = 0.0f;
    float du0_hi0 = 0.0f, du0_hi1 = 0.0f, du0_hi2 = 0.0f, du0_hi3 = 0.0f;
    float dg0_lo0 = 0.0f, dg0_lo1 = 0.0f, dg0_lo2 = 0.0f, dg0_lo3 = 0.0f;
    float du0_lo0 = 0.0f, du0_lo1 = 0.0f, du0_lo2 = 0.0f, du0_lo3 = 0.0f;

    float dg1_hi0 = 0.0f, dg1_hi1 = 0.0f, dg1_hi2 = 0.0f, dg1_hi3 = 0.0f;
    float du1_hi0 = 0.0f, du1_hi1 = 0.0f, du1_hi2 = 0.0f, du1_hi3 = 0.0f;
    float dg1_lo0 = 0.0f, dg1_lo1 = 0.0f, dg1_lo2 = 0.0f, dg1_lo3 = 0.0f;
    float du1_lo0 = 0.0f, du1_lo1 = 0.0f, du1_lo2 = 0.0f, du1_lo3 = 0.0f;

    unsigned int k_tiles = cols >> 6;
    for (unsigned int kt = 0; kt < k_tiles; ++kt) {
        size_t coff = (size_t)kt * 32 + t * 4;
        size_t soff = (size_t)kt * 4;
        unsigned int ga0 = *reinterpret_cast<const unsigned int*>(gc0 + coff);
        unsigned int ga1 = *reinterpret_cast<const unsigned int*>(gc1 + coff);
        unsigned int ga2 = *reinterpret_cast<const unsigned int*>(gc0 + coff + 16);
        unsigned int ga3 = *reinterpret_cast<const unsigned int*>(gc1 + coff + 16);
        unsigned int sga = (t == 0) ? *reinterpret_cast<const unsigned int*>(gs0 + soff)
                         : ((t == 1) ? *reinterpret_cast<const unsigned int*>(gs1 + soff) : 0u);

        unsigned int ua0 = *reinterpret_cast<const unsigned int*>(uc0 + coff);
        unsigned int ua1 = *reinterpret_cast<const unsigned int*>(uc1 + coff);
        unsigned int ua2 = *reinterpret_cast<const unsigned int*>(uc0 + coff + 16);
        unsigned int ua3 = *reinterpret_cast<const unsigned int*>(uc1 + coff + 16);
        unsigned int sua = (t == 0) ? *reinterpret_cast<const unsigned int*>(us0 + soff)
                         : ((t == 1) ? *reinterpret_cast<const unsigned int*>(us1 + soff) : 0u);

        // Piece 0 (scale g0) -> hi accumulators
        {
            unsigned int b0 = has_b0 ? *reinterpret_cast<const unsigned int*>(ac0 + coff) : 0u;
            unsigned int b1 = has_b0 ? *reinterpret_cast<const unsigned int*>(ac0 + coff + 16) : 0u;
            unsigned int sb = (t == 0 && has_b0) ? *reinterpret_cast<const unsigned int*>(as0 + soff) : 0u;
            mma_nvfp4_m16n8k64(dg0_hi0, dg0_hi1, dg0_hi2, dg0_hi3, ga0, ga1, ga2, ga3, b0, b1, sga, sb);
            mma_nvfp4_m16n8k64(du0_hi0, du0_hi1, du0_hi2, du0_hi3, ua0, ua1, ua2, ua3, b0, b1, sua, sb);
            if (has_tile1) {
                unsigned int b1_0 = has_b1 ? *reinterpret_cast<const unsigned int*>(ac1 + coff) : 0u;
                unsigned int b1_1 = has_b1 ? *reinterpret_cast<const unsigned int*>(ac1 + coff + 16) : 0u;
                unsigned int sb1 = (t == 0 && has_b1) ? *reinterpret_cast<const unsigned int*>(as1 + soff) : 0u;
                mma_nvfp4_m16n8k64(dg1_hi0, dg1_hi1, dg1_hi2, dg1_hi3, ga0, ga1, ga2, ga3, b1_0, b1_1, sga, sb1);
                mma_nvfp4_m16n8k64(du1_hi0, du1_hi1, du1_hi2, du1_hi3, ua0, ua1, ua2, ua3, b1_0, b1_1, sua, sb1);
            }
        }
        // Pieces 1 & 2 (scale g1) -> lo accumulators
#pragma unroll
        for (int p = 1; p < NVFP4_ACT_PIECES; ++p) {
            size_t pc = (size_t)p * piece_code_stride;
            size_t ps = (size_t)p * piece_scale_stride;
            unsigned int b0 = has_b0 ? *reinterpret_cast<const unsigned int*>(ac0 + pc + coff) : 0u;
            unsigned int b1 = has_b0 ? *reinterpret_cast<const unsigned int*>(ac0 + pc + coff + 16) : 0u;
            unsigned int sb = (t == 0 && has_b0) ? *reinterpret_cast<const unsigned int*>(as0 + ps + soff) : 0u;
            mma_nvfp4_m16n8k64(dg0_lo0, dg0_lo1, dg0_lo2, dg0_lo3, ga0, ga1, ga2, ga3, b0, b1, sga, sb);
            mma_nvfp4_m16n8k64(du0_lo0, du0_lo1, du0_lo2, du0_lo3, ua0, ua1, ua2, ua3, b0, b1, sua, sb);
            if (has_tile1) {
                unsigned int b1_0 = has_b1 ? *reinterpret_cast<const unsigned int*>(ac1 + pc + coff) : 0u;
                unsigned int b1_1 = has_b1 ? *reinterpret_cast<const unsigned int*>(ac1 + pc + coff + 16) : 0u;
                unsigned int sb1 = (t == 0 && has_b1) ? *reinterpret_cast<const unsigned int*>(as1 + ps + soff) : 0u;
                mma_nvfp4_m16n8k64(dg1_lo0, dg1_lo1, dg1_lo2, dg1_lo3, ga0, ga1, ga2, ga3, b1_0, b1_1, sga, sb1);
                mma_nvfp4_m16n8k64(du1_lo0, du1_lo1, du1_lo2, du1_lo3, ua0, ua1, ua2, ua3, b1_0, b1_1, sua, sb1);
            }
        }
    }

    float gs2 = gate_scale2[e];
    float us2 = up_scale2[e];
    unsigned int c0 = t * 2;
    unsigned int c1 = c0 + 1;
    if (c0 < count) {
        size_t tok = rec[2 + c0];
        float gv0 = act_gscales[2 * tok], gv1 = act_gscales[2 * tok + 1];
        unsigned int slot = rec[2 + NVFP4_MMA_VECTORS + c0];
        float g0 = (dg0_hi0 * gv0 + dg0_lo0 * gv1) * gs2;
        float u0 = (du0_hi0 * gv0 + du0_lo0 * gv1) * us2;
        gated[(size_t)slot * intermediate + row0] = (g0 / (1.0f + expf(-g0))) * u0;
        float g2 = (dg0_hi2 * gv0 + dg0_lo2 * gv1) * gs2;
        float u2 = (du0_hi2 * gv0 + du0_lo2 * gv1) * us2;
        gated[(size_t)slot * intermediate + row1] = (g2 / (1.0f + expf(-g2))) * u2;
    }
    if (c1 < count) {
        size_t tok = rec[2 + c1];
        float gv0 = act_gscales[2 * tok], gv1 = act_gscales[2 * tok + 1];
        unsigned int slot = rec[2 + NVFP4_MMA_VECTORS + c1];
        float g1 = (dg0_hi1 * gv0 + dg0_lo1 * gv1) * gs2;
        float u1 = (du0_hi1 * gv0 + du0_lo1 * gv1) * us2;
        gated[(size_t)slot * intermediate + row0] = (g1 / (1.0f + expf(-g1))) * u1;
        float g3 = (dg0_hi3 * gv0 + dg0_lo3 * gv1) * gs2;
        float u3 = (du0_hi3 * gv0 + du0_lo3 * gv1) * us2;
        gated[(size_t)slot * intermediate + row1] = (g3 / (1.0f + expf(-g3))) * u3;
    }
    if (has_tile1) {
        unsigned int c2 = 8 + c0;
        unsigned int c3 = 8 + c1;
        if (c2 < count) {
            size_t tok = rec[2 + c2];
            float gv0 = act_gscales[2 * tok], gv1 = act_gscales[2 * tok + 1];
            unsigned int slot = rec[2 + NVFP4_MMA_VECTORS + c2];
            float g0 = (dg1_hi0 * gv0 + dg1_lo0 * gv1) * gs2;
            float u0 = (du1_hi0 * gv0 + du1_lo0 * gv1) * us2;
            gated[(size_t)slot * intermediate + row0] = (g0 / (1.0f + expf(-g0))) * u0;
            float g2 = (dg1_hi2 * gv0 + dg1_lo2 * gv1) * gs2;
            float u2 = (du1_hi2 * gv0 + du1_lo2 * gv1) * us2;
            gated[(size_t)slot * intermediate + row1] = (g2 / (1.0f + expf(-g2))) * u2;
        }
        if (c3 < count) {
            size_t tok = rec[2 + c3];
            float gv0 = act_gscales[2 * tok], gv1 = act_gscales[2 * tok + 1];
            unsigned int slot = rec[2 + NVFP4_MMA_VECTORS + c3];
            float g1 = (dg1_hi1 * gv0 + dg1_lo1 * gv1) * gs2;
            float u1 = (du1_hi1 * gv0 + du1_lo1 * gv1) * us2;
            gated[(size_t)slot * intermediate + row0] = (g1 / (1.0f + expf(-g1))) * u1;
            float g3 = (dg1_hi3 * gv0 + dg1_lo3 * gv1) * gs2;
            float u3 = (du1_hi3 * gv0 + du1_lo3 * gv1) * us2;
            gated[(size_t)slot * intermediate + row1] = (g3 / (1.0f + expf(-g3))) * u3;
        }
    }
}

// Native sm_121a NVFP4 block-scaled MMA down projection for grouped prefill jobs (up to 16 tokens/job)
// using 3-piece, 2-scale residual activation quantization.
// Requires `rows % 16 == 0` and `cols % 64 == 0`.
// Grid: ((n_jobs * (rows / 16)).div_ceil(4), 1, 1), block: (128, 1, 1).
extern "C" __global__ void moe_nvfp4_down_mma(const unsigned char* down_codes, const unsigned char* down_scales,
                                              const float* down_scale2, const unsigned char* gated_codes,
                                              const unsigned char* gated_scales, const float* gated_gscales,
                                              const unsigned int* jobs, float* down_out, unsigned int rows,
                                              unsigned int cols, unsigned int n_vecs, unsigned int n_jobs,
                                              const unsigned int* d_num_jobs) {
    unsigned long long warp = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int strips = rows >> 4;
    unsigned long long job = warp / strips;
    unsigned int total_jobs = d_num_jobs ? *d_num_jobs : n_jobs;
    if (job >= total_jobs) return;
    unsigned int strip = (unsigned int)(warp % strips);
    unsigned int lane = threadIdx.x & 31;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3;

    const unsigned int* rec = jobs + job * NVFP4_MMA_JOB_WORDS;
    unsigned int e = rec[0];
    unsigned int count = rec[1];
    unsigned int row0 = strip * 16 + g;
    unsigned int row1 = row0 + 8;

    size_t code_row_stride = cols / 2;
    size_t scale_row_stride = cols / 16;
    size_t expert_code_stride = (size_t)rows * code_row_stride;
    size_t expert_scale_stride = (size_t)rows * scale_row_stride;
    size_t piece_code_stride = (size_t)n_vecs * code_row_stride;
    size_t piece_scale_stride = (size_t)n_vecs * scale_row_stride;

    const unsigned char* dc0 = down_codes + (size_t)e * expert_code_stride + (size_t)row0 * code_row_stride;
    const unsigned char* dc1 = dc0 + 8 * code_row_stride;
    const unsigned char* ds0 = down_scales + (size_t)e * expert_scale_stride + (size_t)row0 * scale_row_stride;
    const unsigned char* ds1 = ds0 + 8 * scale_row_stride;

    bool has_b0 = g < count;
    unsigned int slot0 = has_b0 ? rec[2 + NVFP4_MMA_VECTORS + g] : 0u;
    const unsigned char* gc0 = gated_codes + (size_t)slot0 * code_row_stride;
    const unsigned char* gs0 = gated_scales + (size_t)slot0 * scale_row_stride;

    bool has_tile1 = count > 8;
    bool has_b1 = (8 + g) < count;
    unsigned int slot1 = has_b1 ? rec[2 + NVFP4_MMA_VECTORS + 8 + g] : 0u;
    const unsigned char* gc1 = gated_codes + (size_t)slot1 * code_row_stride;
    const unsigned char* gs1 = gated_scales + (size_t)slot1 * scale_row_stride;

    float d0_hi0 = 0.0f, d0_hi1 = 0.0f, d0_hi2 = 0.0f, d0_hi3 = 0.0f;
    float d0_lo0 = 0.0f, d0_lo1 = 0.0f, d0_lo2 = 0.0f, d0_lo3 = 0.0f;
    float d1_hi0 = 0.0f, d1_hi1 = 0.0f, d1_hi2 = 0.0f, d1_hi3 = 0.0f;
    float d1_lo0 = 0.0f, d1_lo1 = 0.0f, d1_lo2 = 0.0f, d1_lo3 = 0.0f;

    unsigned int k_tiles = cols >> 6;
    for (unsigned int kt = 0; kt < k_tiles; ++kt) {
        size_t coff = (size_t)kt * 32 + t * 4;
        size_t soff = (size_t)kt * 4;
        unsigned int a0 = *reinterpret_cast<const unsigned int*>(dc0 + coff);
        unsigned int a1 = *reinterpret_cast<const unsigned int*>(dc1 + coff);
        unsigned int a2 = *reinterpret_cast<const unsigned int*>(dc0 + coff + 16);
        unsigned int a3 = *reinterpret_cast<const unsigned int*>(dc1 + coff + 16);
        unsigned int sa = (t == 0) ? *reinterpret_cast<const unsigned int*>(ds0 + soff)
                        : ((t == 1) ? *reinterpret_cast<const unsigned int*>(ds1 + soff) : 0u);

        {
            unsigned int b0 = has_b0 ? *reinterpret_cast<const unsigned int*>(gc0 + coff) : 0u;
            unsigned int b1 = has_b0 ? *reinterpret_cast<const unsigned int*>(gc0 + coff + 16) : 0u;
            unsigned int sb = (t == 0 && has_b0) ? *reinterpret_cast<const unsigned int*>(gs0 + soff) : 0u;
            mma_nvfp4_m16n8k64(d0_hi0, d0_hi1, d0_hi2, d0_hi3, a0, a1, a2, a3, b0, b1, sa, sb);
            if (has_tile1) {
                unsigned int b1_0 = has_b1 ? *reinterpret_cast<const unsigned int*>(gc1 + coff) : 0u;
                unsigned int b1_1 = has_b1 ? *reinterpret_cast<const unsigned int*>(gc1 + coff + 16) : 0u;
                unsigned int sb1 = (t == 0 && has_b1) ? *reinterpret_cast<const unsigned int*>(gs1 + soff) : 0u;
                mma_nvfp4_m16n8k64(d1_hi0, d1_hi1, d1_hi2, d1_hi3, a0, a1, a2, a3, b1_0, b1_1, sa, sb1);
            }
        }
#pragma unroll
        for (int p = 1; p < NVFP4_ACT_PIECES; ++p) {
            size_t pc = (size_t)p * piece_code_stride;
            size_t ps = (size_t)p * piece_scale_stride;
            unsigned int b0 = has_b0 ? *reinterpret_cast<const unsigned int*>(gc0 + pc + coff) : 0u;
            unsigned int b1 = has_b0 ? *reinterpret_cast<const unsigned int*>(gc0 + pc + coff + 16) : 0u;
            unsigned int sb = (t == 0 && has_b0) ? *reinterpret_cast<const unsigned int*>(gs0 + ps + soff) : 0u;
            mma_nvfp4_m16n8k64(d0_lo0, d0_lo1, d0_lo2, d0_lo3, a0, a1, a2, a3, b0, b1, sa, sb);
            if (has_tile1) {
                unsigned int b1_0 = has_b1 ? *reinterpret_cast<const unsigned int*>(gc1 + pc + coff) : 0u;
                unsigned int b1_1 = has_b1 ? *reinterpret_cast<const unsigned int*>(gc1 + pc + coff + 16) : 0u;
                unsigned int sb1 = (t == 0 && has_b1) ? *reinterpret_cast<const unsigned int*>(gs1 + ps + soff) : 0u;
                mma_nvfp4_m16n8k64(d1_lo0, d1_lo1, d1_lo2, d1_lo3, a0, a1, a2, a3, b1_0, b1_1, sa, sb1);
            }
        }
    }

    float ds2 = down_scale2[e];
    unsigned int c0 = t * 2;
    unsigned int c1 = c0 + 1;
    if (c0 < count) {
        size_t slot = rec[2 + NVFP4_MMA_VECTORS + c0];
        float g0 = gated_gscales[2 * slot], g1 = gated_gscales[2 * slot + 1];
        down_out[slot * rows + row0] = (d0_hi0 * g0 + d0_lo0 * g1) * ds2;
        down_out[slot * rows + row1] = (d0_hi2 * g0 + d0_lo2 * g1) * ds2;
    }
    if (c1 < count) {
        size_t slot = rec[2 + NVFP4_MMA_VECTORS + c1];
        float g0 = gated_gscales[2 * slot], g1 = gated_gscales[2 * slot + 1];
        down_out[slot * rows + row0] = (d0_hi1 * g0 + d0_lo1 * g1) * ds2;
        down_out[slot * rows + row1] = (d0_hi3 * g0 + d0_lo3 * g1) * ds2;
    }
    if (has_tile1) {
        unsigned int c2 = 8 + c0;
        unsigned int c3 = 8 + c1;
        if (c2 < count) {
            size_t slot = rec[2 + NVFP4_MMA_VECTORS + c2];
            float g0 = gated_gscales[2 * slot], g1 = gated_gscales[2 * slot + 1];
            down_out[slot * rows + row0] = (d1_hi0 * g0 + d1_lo0 * g1) * ds2;
            down_out[slot * rows + row1] = (d1_hi2 * g0 + d1_lo2 * g1) * ds2;
        }
        if (c3 < count) {
            size_t slot = rec[2 + NVFP4_MMA_VECTORS + c3];
            float g0 = gated_gscales[2 * slot], g1 = gated_gscales[2 * slot + 1];
            down_out[slot * rows + row0] = (d1_hi1 * g0 + d1_lo1 * g1) * ds2;
            down_out[slot * rows + row1] = (d1_hi3 * g0 + d1_lo3 * g1) * ds2;
        }
    }
}

// --- Zero-sync device-side expert-grouped NVFP4 verify (`batch <= 8`, CUDA-Graph-safe) ---

// Groups `batch * top_k` (`batch <= 8`) routed `(token, slot)` pairs by unique `expert_id`
// entirely on the device with zero host syncs. Emits `d_num_jobs[0]` records of
// `NVFP4_JOB_WORDS = 18` u32 words:
//   [0] = expert_id, [1] = count (1..=8), [2..10] = token_ids, [10..18] = slot_ids.
// Launched as 1 block of 64 threads.
extern "C" __global__ void moe_nvfp4_build_verify_jobs(const unsigned int* expert_ids, unsigned int* jobs,
                                                       unsigned int* d_num_jobs, unsigned int batch,
                                                       unsigned int top_k) {
    __shared__ unsigned int s_ids[128];
    __shared__ unsigned int s_jobs[128 * NVFP4_JOB_WORDS];
    __shared__ short s_map[256];
    __shared__ unsigned int s_n_jobs;

    unsigned int total = batch * top_k;
    // Fast parallel 2-warp path for speculative verify (`total <= 64`, e.g. `batch <= 8, top_k <= 8`).
    // Handles arbitrary duplicate counts by opening a new job whenever `dup_before % 8 == 0`.
    if (total <= 64u && blockDim.x == 64u) {
        __shared__ unsigned int s_e[64];
        __shared__ unsigned int s_warp0_cnt;
        unsigned int tid = threadIdx.x;
        if (tid < total) s_e[tid] = expert_ids[tid];
        __syncthreads();
        unsigned int my_e = (tid < total) ? s_e[tid] : 0u;
        unsigned int dup_before = 0u;
        if (tid < total) {
            for (unsigned int i = 0u; i < tid; ++i) {
                if (s_e[i] == my_e) ++dup_before;
            }
        }
        unsigned int is_head = (tid < total && (dup_before & (NVFP4_GROUP_VECTORS - 1u)) == 0u) ? 1u : 0u;
        unsigned int warp = tid >> 5;
        unsigned int lane = tid & 31u;
        unsigned int mask = __ballot_sync(0xffffffffu, is_head);
        unsigned int rank_in_warp = __popc(mask & ((1u << lane) - 1u));
        if (tid == 0u) s_warp0_cnt = __popc(mask);
        __syncthreads();
        unsigned int jid = rank_in_warp + (warp == 1u ? s_warp0_cnt : 0u);
        if (tid == 32u) *d_num_jobs = s_warp0_cnt + __popc(mask);
        if (tid < total && is_head) {
            unsigned int* rec = jobs + (size_t)jid * NVFP4_JOB_WORDS;
            rec[0] = my_e;
            unsigned int c = 0u;
            for (unsigned int i = tid; i < total && c < NVFP4_GROUP_VECTORS; ++i) {
                if (s_e[i] == my_e) {
                    rec[2u + c] = i / top_k;
                    rec[10u + c] = i;
                    ++c;
                }
            }
            rec[1] = c;
        }
        return;
    }
    if (total <= 128u) {
        for (unsigned int i = threadIdx.x; i < 256u; i += blockDim.x) s_map[i] = -1;
        for (unsigned int i = threadIdx.x; i < total; i += blockDim.x) s_ids[i] = expert_ids[i];
        __syncthreads();
        if (threadIdx.x == 0u) {
            unsigned int n_jobs = 0u;
            for (unsigned int slot = 0u; slot < total; ++slot) {
                unsigned int e = s_ids[slot];
                unsigned int tok = slot / top_k;
                unsigned int found = n_jobs;
                if (e < 256u) {
                    short mapped = s_map[e];
                    if (mapped >= 0) {
                        unsigned int j = (unsigned int)mapped;
                        if (s_jobs[j * NVFP4_JOB_WORDS + 1u] < NVFP4_GROUP_VECTORS) found = j;
                    }
                } else {
                    for (unsigned int j = 0u; j < n_jobs; ++j) {
                        unsigned int* rec = s_jobs + j * NVFP4_JOB_WORDS;
                        if (rec[0] == e && rec[1] < NVFP4_GROUP_VECTORS) {
                            found = j;
                            break;
                        }
                    }
                }
                unsigned int* rec = s_jobs + found * NVFP4_JOB_WORDS;
                if (found == n_jobs) {
                    rec[0] = e;
                    rec[1] = 1u;
                    rec[2] = tok;
                    rec[10] = slot;
                    if (e < 256u) s_map[e] = (short)n_jobs;
                    ++n_jobs;
                } else {
                    unsigned int c = rec[1];
                    rec[2u + c] = tok;
                    rec[10u + c] = slot;
                    rec[1] = c + 1u;
                }
            }
            s_n_jobs = n_jobs;
            *d_num_jobs = n_jobs;
        }
        __syncthreads();
        unsigned int words = s_n_jobs * NVFP4_JOB_WORDS;
        for (unsigned int i = threadIdx.x; i < words; i += blockDim.x) jobs[i] = s_jobs[i];
        return;
    }

    if (threadIdx.x != 0u) return;
    unsigned int n_jobs = 0u;
    for (unsigned int slot = 0u; slot < total; ++slot) {
        unsigned int e = expert_ids[slot];
        unsigned int tok = slot / top_k;
        unsigned int found = n_jobs;
        for (unsigned int j = 0u; j < n_jobs; ++j) {
            unsigned int* rec = jobs + (size_t)j * NVFP4_JOB_WORDS;
            if (rec[0] == e && rec[1] < NVFP4_GROUP_VECTORS) {
                found = j;
                break;
            }
        }
        unsigned int* rec = jobs + (size_t)found * NVFP4_JOB_WORDS;
        if (found == n_jobs) {
            rec[0] = e;
            rec[1] = 1u;
            rec[2] = tok;
            rec[10] = slot;
            ++n_jobs;
        } else {
            unsigned int c = rec[1];
            rec[2u + c] = tok;
            rec[10u + c] = slot;
            rec[1] = c + 1u;
        }
    }
    *d_num_jobs = n_jobs;
}

template <int C>
__device__ __forceinline__ void moe_nvfp4_gate_up_verify_c(const unsigned char* gate_codes,
                                                           const unsigned char* gate_scales, const float* gate_scale2,
                                                           const unsigned char* up_codes, const unsigned char* up_scales,
                                                           const float* up_scale2, const float* x,
                                                           const unsigned int* rec, float* gated,
                                                           unsigned int intermediate, unsigned int cols,
                                                           unsigned int segs, unsigned int row, unsigned int seg,
                                                           unsigned int e, unsigned int count) {
    unsigned int toks[C];
    unsigned int slots[C];
    float acc_g[C];
    float acc_u[C];
#pragma unroll
    for (int v = 0; v < C; ++v) {
        toks[v] = (v < (int)count) ? rec[2 + v] : 0u;
        slots[v] = (v < (int)count) ? rec[10 + v] : 0u;
        acc_g[v] = 0.0f;
        acc_u[v] = 0.0f;
    }
    if (row < intermediate) {
        unsigned int blocks = cols / 16u;
        size_t expert_code_stride = (size_t)intermediate * (cols / 2u);
        size_t expert_scale_stride = (size_t)intermediate * blocks;
        const uint2* gc = reinterpret_cast<const uint2*>(
            gate_codes + (size_t)e * expert_code_stride + (size_t)row * (cols / 2u));
        const unsigned char* gs = gate_scales + (size_t)e * expert_scale_stride + (size_t)row * blocks;
        const uint2* uc = reinterpret_cast<const uint2*>(
            up_codes + (size_t)e * expert_code_stride + (size_t)row * (cols / 2u));
        const unsigned char* us = up_scales + (size_t)e * expert_scale_stride + (size_t)row * blocks;
        for (unsigned int k = seg; k < blocks; k += segs) {
            float2 sc = decode_e4m3x2(gs[k], us[k]);
            uint2 gbits = gc[k];
            float2 gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7;
            decode_e2m1x8(gbits.x, gw0, gw1, gw2, gw3);
            decode_e2m1x8(gbits.y, gw4, gw5, gw6, gw7);
            uint2 ubits = uc[k];
            float2 uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7;
            decode_e2m1x8(ubits.x, uw0, uw1, uw2, uw3);
            decode_e2m1x8(ubits.y, uw4, uw5, uw6, uw7);
#pragma unroll
            for (int v = 0; v < C; ++v) {
                if (v < (int)count) {
                    const float4* xb = reinterpret_cast<const float4*>(x + (size_t)toks[v] * cols + 16u * k);
                    float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
                    float pg = (gw0.x * f0.x + gw0.y * f0.y + gw1.x * f0.z + gw1.y * f0.w)
                             + (gw2.x * f1.x + gw2.y * f1.y + gw3.x * f1.z + gw3.y * f1.w)
                             + (gw4.x * f2.x + gw4.y * f2.y + gw5.x * f2.z + gw5.y * f2.w)
                             + (gw6.x * f3.x + gw6.y * f3.y + gw7.x * f3.z + gw7.y * f3.w);
                    float pu = (uw0.x * f0.x + uw0.y * f0.y + uw1.x * f0.z + uw1.y * f0.w)
                             + (uw2.x * f1.x + uw2.y * f1.y + uw3.x * f1.z + uw3.y * f1.w)
                             + (uw4.x * f2.x + uw4.y * f2.y + uw5.x * f2.z + uw5.y * f2.w)
                             + (uw6.x * f3.x + uw6.y * f3.y + uw7.x * f3.z + uw7.y * f3.w);
                    acc_g[v] += pg * sc.x;
                    acc_u[v] += pu * sc.y;
                }
            }
        }
    }
    for (unsigned int offset = segs / 2u; offset > 0u; offset /= 2u) {
#pragma unroll
        for (int v = 0; v < C; ++v) {
            if (v < (int)count) {
                acc_g[v] += __shfl_xor_sync(0xffffffffu, acc_g[v], offset);
                acc_u[v] += __shfl_xor_sync(0xffffffffu, acc_u[v], offset);
            }
        }
    }
    if (seg == 0u && row < intermediate) {
        float gs2 = gate_scale2[e];
        float us2 = up_scale2[e];
#pragma unroll
        for (int v = 0; v < C; ++v) {
            if (v < (int)count) {
                float g = acc_g[v] * gs2;
                float u = acc_u[v] * us2;
                gated[(size_t)slots[v] * intermediate + row] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
}

// Device-driven grouped NVFP4 gate/up/SwiGLU for verify (`batch <= 8`).
// Grid: `(blocks(intermediate), max_jobs, 1)`, block: `(256, 1, 1)`.
// Blocks with `blockIdx.y >= *d_num_jobs` return immediately so the grid is fixed for CUDA Graph
// capture while reading each active expert's weights exactly once across all routed tokens.
extern "C" __global__ void moe_nvfp4_gate_up_verify_jobs(const unsigned char* gate_codes,
                                                         const unsigned char* gate_scales, const float* gate_scale2,
                                                         const unsigned char* up_codes, const unsigned char* up_scales,
                                                         const float* up_scale2, const float* x,
                                                         const unsigned int* jobs, const unsigned int* d_num_jobs,
                                                         float* gated, unsigned int intermediate, unsigned int cols,
                                                         unsigned int segs) {
    unsigned int job = blockIdx.y;
    if (job >= *d_num_jobs) return;
    unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = thread / segs;
    unsigned int seg = thread % segs;
    const unsigned int* rec = jobs + (size_t)job * NVFP4_JOB_WORDS;
    unsigned int e = rec[0];
    unsigned int count = rec[1];
    switch (count) {
        case 1u:
            moe_nvfp4_gate_up_verify_c<1>(gate_codes, gate_scales, gate_scale2, up_codes, up_scales, up_scale2, x, rec,
                                          gated, intermediate, cols, segs, row, seg, e, 1u);
            break;
        case 2u:
            moe_nvfp4_gate_up_verify_c<2>(gate_codes, gate_scales, gate_scale2, up_codes, up_scales, up_scale2, x, rec,
                                          gated, intermediate, cols, segs, row, seg, e, 2u);
            break;
        case 3u:
            moe_nvfp4_gate_up_verify_c<3>(gate_codes, gate_scales, gate_scale2, up_codes, up_scales, up_scale2, x, rec,
                                          gated, intermediate, cols, segs, row, seg, e, 3u);
            break;
        case 4u:
            moe_nvfp4_gate_up_verify_c<4>(gate_codes, gate_scales, gate_scale2, up_codes, up_scales, up_scale2, x, rec,
                                          gated, intermediate, cols, segs, row, seg, e, 4u);
            break;
        default:
            moe_nvfp4_gate_up_verify_c<NVFP4_GROUP_VECTORS>(gate_codes, gate_scales, gate_scale2, up_codes, up_scales,
                                                            up_scale2, x, rec, gated, intermediate, cols, segs, row,
                                                            seg, e, count);
            break;
    }
}

template <int C>
__device__ __forceinline__ void moe_nvfp4_down_verify_c(const unsigned char* down_codes,
                                                        const unsigned char* down_scales, const float* down_scale2,
                                                        const float* gated, const unsigned int* rec, float* down_out,
                                                        unsigned int rows, unsigned int cols, unsigned int segs,
                                                        unsigned int row, unsigned int seg, unsigned int e,
                                                        unsigned int count) {
    unsigned int slots[C];
    float acc[C];
#pragma unroll
    for (int v = 0; v < C; ++v) {
        slots[v] = (v < (int)count) ? rec[10 + v] : 0u;
        acc[v] = 0.0f;
    }
    if (row < rows) {
        size_t expert_code_stride = (size_t)rows * (cols / 2u);
        size_t expert_scale_stride = (size_t)rows * (cols / 16u);
        const unsigned char* row_codes = down_codes + (size_t)e * expert_code_stride + (size_t)row * (cols / 2u);
        const unsigned char* row_scales = down_scales + (size_t)e * expert_scale_stride + (size_t)row * (cols / 16u);
        if ((cols & 31u) == 0u && ((size_t)row_codes & 15u) == 0u && ((size_t)row_scales & 1u) == 0u) {
            unsigned int pairs = cols / 32u;
            const uint4* dc = reinterpret_cast<const uint4*>(row_codes);
            const unsigned short* ds = reinterpret_cast<const unsigned short*>(row_scales);
            for (unsigned int p = seg; p < pairs; p += segs) {
                unsigned short dsc16 = ds[p];
                float2 dsc = decode_e4m3x2(dsc16 & 0xffu, dsc16 >> 8);
                uint4 dq = dc[p];
                {
                    float2 w0, w1, w2, w3, w4, w5, w6, w7;
                    decode_e2m1x8(dq.x, w0, w1, w2, w3);
                    decode_e2m1x8(dq.y, w4, w5, w6, w7);
#pragma unroll
                    for (int v = 0; v < C; ++v) {
                        if (v < (int)count) {
                            const float4* gb = reinterpret_cast<const float4*>(gated + (size_t)slots[v] * cols + 32u * p);
                            float4 f0 = gb[0], f1 = gb[1], f2 = gb[2], f3 = gb[3];
                            float dot = (w0.x * f0.x + w0.y * f0.y + w1.x * f0.z + w1.y * f0.w)
                                      + (w2.x * f1.x + w2.y * f1.y + w3.x * f1.z + w3.y * f1.w)
                                      + (w4.x * f2.x + w4.y * f2.y + w5.x * f2.z + w5.y * f2.w)
                                      + (w6.x * f3.x + w6.y * f3.y + w7.x * f3.z + w7.y * f3.w);
                            acc[v] += dot * dsc.x;
                        }
                    }
                }
                {
                    float2 w0, w1, w2, w3, w4, w5, w6, w7;
                    decode_e2m1x8(dq.z, w0, w1, w2, w3);
                    decode_e2m1x8(dq.w, w4, w5, w6, w7);
#pragma unroll
                    for (int v = 0; v < C; ++v) {
                        if (v < (int)count) {
                            const float4* gb =
                                reinterpret_cast<const float4*>(gated + (size_t)slots[v] * cols + 32u * p + 16u);
                            float4 f0 = gb[0], f1 = gb[1], f2 = gb[2], f3 = gb[3];
                            float dot = (w0.x * f0.x + w0.y * f0.y + w1.x * f0.z + w1.y * f0.w)
                                      + (w2.x * f1.x + w2.y * f1.y + w3.x * f1.z + w3.y * f1.w)
                                      + (w4.x * f2.x + w4.y * f2.y + w5.x * f2.z + w5.y * f2.w)
                                      + (w6.x * f3.x + w6.y * f3.y + w7.x * f3.z + w7.y * f3.w);
                            acc[v] += dot * dsc.y;
                        }
                    }
                }
            }
        } else {
            unsigned int blocks = cols / 16u;
            const uint2* dc = reinterpret_cast<const uint2*>(row_codes);
            const unsigned char* ds = row_scales;
            for (unsigned int k = seg; k < blocks; k += segs) {
                float dscale = decode_e4m3x2(ds[k], 0u).x;
                uint2 dbits = dc[k];
                float2 w0, w1, w2, w3, w4, w5, w6, w7;
                decode_e2m1x8(dbits.x, w0, w1, w2, w3);
                decode_e2m1x8(dbits.y, w4, w5, w6, w7);
#pragma unroll
                for (int v = 0; v < C; ++v) {
                    if (v < (int)count) {
                        const float4* gb = reinterpret_cast<const float4*>(gated + (size_t)slots[v] * cols + 16u * k);
                        float4 f0 = gb[0], f1 = gb[1], f2 = gb[2], f3 = gb[3];
                        float p = (w0.x * f0.x + w0.y * f0.y + w1.x * f0.z + w1.y * f0.w)
                                + (w2.x * f1.x + w2.y * f1.y + w3.x * f1.z + w3.y * f1.w)
                                + (w4.x * f2.x + w4.y * f2.y + w5.x * f2.z + w5.y * f2.w)
                                + (w6.x * f3.x + w6.y * f3.y + w7.x * f3.z + w7.y * f3.w);
                        acc[v] += p * dscale;
                    }
                }
            }
        }
    }
    for (unsigned int offset = segs / 2u; offset > 0u; offset /= 2u) {
#pragma unroll
        for (int v = 0; v < C; ++v) {
            if (v < (int)count) acc[v] += __shfl_xor_sync(0xffffffffu, acc[v], offset);
        }
    }
    if (seg == 0u && row < rows) {
        float ds2 = down_scale2[e];
#pragma unroll
        for (int v = 0; v < C; ++v) {
            if (v < (int)count) down_out[(size_t)slots[v] * rows + row] = acc[v] * ds2;
        }
    }
}

// Builds grouped sm_121a FP4 MMA prefill jobs (up to 16 tokens per job, `NVFP4_MMA_JOB_WORDS = 34`
// u32s per job) entirely on the device with zero host syncs.
// Requires `num_experts <= 256` and `batch * top_k <= 8192`.
// Grid: `(1, 1, 1)`, block: `(256, 1, 1)`.
extern "C" __global__ void moe_nvfp4_build_mma_jobs(const unsigned int* expert_ids, unsigned int* jobs,
                                                    unsigned int* d_num_jobs, unsigned int batch, unsigned int top_k,
                                                    unsigned int num_experts) {
    __shared__ unsigned int s_ids[8192];
    __shared__ unsigned int s_cnt[256];
    __shared__ unsigned int s_off[256];

    unsigned int total = batch * top_k;
    for (unsigned int i = threadIdx.x; i < total; i += blockDim.x) s_ids[i] = expert_ids[i];
    __syncthreads();

    unsigned int e = threadIdx.x;
    unsigned int my_count = 0u;
    if (e < num_experts) {
        for (unsigned int slot = 0u; slot < total; ++slot) {
            if (s_ids[slot] == e) ++my_count;
        }
        s_cnt[e] = (my_count + NVFP4_MMA_VECTORS - 1u) / NVFP4_MMA_VECTORS;
    }
    __syncthreads();

    if (e == 0u) {
        unsigned int acc = 0u;
        for (unsigned int i = 0u; i < num_experts; ++i) {
            s_off[i] = acc;
            acc += s_cnt[i];
        }
        *d_num_jobs = acc;
    }
    __syncthreads();

    if (e < num_experts && my_count > 0u) {
        unsigned int job_idx = s_off[e];
        unsigned int in_job = 0u;
        unsigned int* rec = jobs + (size_t)job_idx * NVFP4_MMA_JOB_WORDS;
        for (unsigned int slot = 0u; slot < total; ++slot) {
            if (s_ids[slot] != e) continue;
            if (in_job == 0u) {
                rec = jobs + (size_t)job_idx * NVFP4_MMA_JOB_WORDS;
                rec[0] = e;
            }
            rec[2u + in_job] = slot / top_k;
            rec[2u + NVFP4_MMA_VECTORS + in_job] = slot;
            ++in_job;
            if (in_job == NVFP4_MMA_VECTORS) {
                rec[1] = NVFP4_MMA_VECTORS;
                ++job_idx;
                in_job = 0u;
            }
        }
        if (in_job > 0u) {
            rec[1] = in_job;
        }
    }
}

// Device-driven grouped NVFP4 down projection for verify (`batch <= 8`).
// Grid: `(blocks(rows), max_jobs, 1)`, block: `(256, 1, 1)`.
extern "C" __global__ void moe_nvfp4_down_verify_jobs(const unsigned char* down_codes,
                                                      const unsigned char* down_scales, const float* down_scale2,
                                                      const float* gated, const unsigned int* jobs,
                                                      const unsigned int* d_num_jobs, float* down_out,
                                                      unsigned int rows, unsigned int cols, unsigned int segs) {
    unsigned int job = blockIdx.y;
    if (job >= *d_num_jobs) return;
    unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int row = thread / segs;
    unsigned int seg = thread % segs;
    const unsigned int* rec = jobs + (size_t)job * NVFP4_JOB_WORDS;
    unsigned int e = rec[0];
    unsigned int count = rec[1];
    switch (count) {
        case 1u:
            moe_nvfp4_down_verify_c<1>(down_codes, down_scales, down_scale2, gated, rec, down_out, rows, cols, segs,
                                       row, seg, e, 1u);
            break;
        case 2u:
            moe_nvfp4_down_verify_c<2>(down_codes, down_scales, down_scale2, gated, rec, down_out, rows, cols, segs,
                                       row, seg, e, 2u);
            break;
        case 3u:
            moe_nvfp4_down_verify_c<3>(down_codes, down_scales, down_scale2, gated, rec, down_out, rows, cols, segs,
                                       row, seg, e, 3u);
            break;
        case 4u:
            moe_nvfp4_down_verify_c<4>(down_codes, down_scales, down_scale2, gated, rec, down_out, rows, cols, segs,
                                       row, seg, e, 4u);
            break;
        default:
            moe_nvfp4_down_verify_c<NVFP4_GROUP_VECTORS>(down_codes, down_scales, down_scale2, gated, rec, down_out,
                                                         rows, cols, segs, row, seg, e, count);
            break;
    }
}

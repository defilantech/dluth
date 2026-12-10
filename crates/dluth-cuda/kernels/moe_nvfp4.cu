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

// Vectorized deterministic weighted sum of each token's `top_k` expert down projections.
// Requires `rows % 4 == 0`, `top_k <= MAX_ROUTER_TOPK`, and 16-byte aligned `down_out`/`out`.
// Grid: ((rows / 4).div_ceil(256), batch, 1), block: (256, 1, 1).
extern "C" __global__ void moe_nvfp4_weighted_reduce_vec4(const float* down_out, const float* weights, float* out,
                                                          unsigned int rows, unsigned int top_k) {
    __shared__ float s_w[MAX_ROUTER_TOPK];
    unsigned int t = blockIdx.y;
    if (threadIdx.x < top_k) s_w[threadIdx.x] = weights[(size_t)t * top_k + threadIdx.x];
    __syncthreads();
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int vecs = rows >> 2;
    if (v >= vecs) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4* d4 = reinterpret_cast<const float4*>(down_out + (size_t)t * top_k * rows);
    for (unsigned int s = 0u; s < top_k; ++s) {
        float w = s_w[s];
        float4 x = d4[(size_t)s * vecs + v];
        acc.x += w * x.x;
        acc.y += w * x.y;
        acc.z += w * x.z;
        acc.w += w * x.w;
    }
    reinterpret_cast<float4*>(out + (size_t)t * rows)[v] = acc;
}

// --- Blackwell sm_121a native block-scaled NVFP4 MMA routed expert prefill ---

#define NVFP4_MMA_VECTORS 64
#define NVFP4_MMA_JOB_WORDS (2 + 2 * NVFP4_MMA_VECTORS)
#define NVFP4_ACT_PIECES 3
// Shared-memory code row stride in u32s: 12 u32s = 48 bytes (16-byte aligned for cp.async.cg and
// bank-conflict-free for m16n8k64 lane mapping `(g * 12 + t) % 32`).
#define NVFP4_SROW 12

__device__ __forceinline__ void nvfp4_cp_async_16(void* dst_smem, const void* src_gmem, bool pred) {
    unsigned int dst = static_cast<unsigned int>(__cvta_generic_to_shared(dst_smem));
    unsigned int src_size = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src_gmem), "r"(src_size)
                 : "memory");
}

__device__ __forceinline__ void nvfp4_cp_async_4(void* dst_smem, const void* src_gmem, bool pred) {
    unsigned int dst = static_cast<unsigned int>(__cvta_generic_to_shared(dst_smem));
    unsigned int src_size = pred ? 4u : 0u;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src_gmem), "r"(src_size)
                 : "memory");
}

__device__ __forceinline__ void nvfp4_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void nvfp4_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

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

// Quantizes 16 floats in `vals` to one NVFP4 block (piece 0), subtracts the quantized value
// in place so `vals` holds the residual, and returns `max(|residual|)`.
__device__ __forceinline__ float nvfp4_quantize_block16_piece0(float vals[16], float bmax, float g0,
                                                               unsigned char* out_scale,
                                                               unsigned long long* out_code) {
    unsigned char sb0_byte = nvfp4_f32_to_ue4m3(bmax / (6.0f * g0));
    *out_scale = sb0_byte;
    float sb0 = decode_e4m3x2(sb0_byte, 0u).x * g0;
    float inv0 = (sb0 > 0.0f) ? (1.0f / sb0) : 0.0f;
    unsigned long long packed0 = 0ull;
    float rmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q0, q1;
        unsigned int lo = nvfp4_f32_to_e2m1(vals[2 * i] * inv0, &q0);
        unsigned int hi = nvfp4_f32_to_e2m1(vals[2 * i + 1] * inv0, &q1);
        packed0 |= ((unsigned long long)((hi << 4) | lo)) << (8 * i);
        float r0 = vals[2 * i] - q0 * sb0;
        float r1 = vals[2 * i + 1] - q1 * sb0;
        vals[2 * i] = r0;
        vals[2 * i + 1] = r1;
        float a0 = fabsf(r0);
        float a1 = fabsf(r1);
        if (a0 > rmax) rmax = a0;
        if (a1 > rmax) rmax = a1;
    }
    *out_code = packed0;
    return rmax;
}

// Quantizes 16 residual floats in `vals` to the final NVFP4 piece (piece 1).
__device__ __forceinline__ void nvfp4_quantize_block16_final(const float vals[16], float rmax, float g1,
                                                             unsigned char* out_scale,
                                                             unsigned long long* out_code) {
    unsigned char sb1_byte = nvfp4_f32_to_ue4m3(rmax / (6.0f * g1));
    *out_scale = sb1_byte;
    float sb1 = decode_e4m3x2(sb1_byte, 0u).x * g1;
    float inv1 = (sb1 > 0.0f) ? (1.0f / sb1) : 0.0f;
    unsigned long long packed1 = 0ull;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float q0, q1;
        unsigned int lo = nvfp4_f32_to_e2m1(vals[2 * i] * inv1, &q0);
        unsigned int hi = nvfp4_f32_to_e2m1(vals[2 * i + 1] * inv1, &q1);
        packed1 |= ((unsigned long long)((hi << 4) | lo)) << (8 * i);
    }
    *out_code = packed1;
}

// Warp-per-vector single-pass register-resident 3-piece NVFP4 activation quantizer for
// `cols <= 512` (`blocks = cols / 16 <= 32`, multiple of 64). Each lane owns one 16-float
// block across all 3 pieces with zero shared memory, zero `__syncthreads()`, and one DRAM read.
// Grid: (n_vecs.div_ceil(4), 1, 1), block: (128, 1, 1).
extern "C" __global__ void moe_nvfp4_quantize_acts_w32(const float* x, unsigned char* codes, unsigned char* scales,
                                                       float* global_scales, unsigned int n_vecs, unsigned int cols) {
    unsigned int v = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (v >= n_vecs) return;
    unsigned int b = threadIdx.x & 31u;
    unsigned int blocks = cols >> 4;
    bool live = b < blocks;

    float vals[16];
    float bmax = 0.0f;
    if (live) {
        const float4* xb = reinterpret_cast<const float4*>(x + (size_t)v * cols + 16u * b);
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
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
    float m0 = bmax;
    for (int o = 16; o > 0; o >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, m0, o);
        if (other > m0) m0 = other;
    }
    float g0 = (m0 > 0.0f) ? (m0 / (6.0f * 448.0f)) : 1.0f;
    if (b == 0u) global_scales[2 * (size_t)v] = g0;

    size_t piece_code_stride = (size_t)n_vecs * (cols >> 1);
    size_t piece_scale_stride = (size_t)n_vecs * blocks;
    float rmax = 0.0f;
    if (live) {
        unsigned long long* code0 = reinterpret_cast<unsigned long long*>(codes + (size_t)v * (cols >> 1)) + b;
        unsigned char* scale0 = scales + (size_t)v * blocks + b;
        rmax = nvfp4_quantize_block16_piece0(vals, bmax, g0, scale0, code0);
    }

    float m1 = rmax;
    for (int o = 16; o > 0; o >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, m1, o);
        if (other > m1) m1 = other;
    }
    float g1 = (m1 > 0.0f) ? (m1 / (6.0f * 448.0f)) : 1.0f;
    if (b == 0u) global_scales[2 * (size_t)v + 1] = g1;

    if (live) {
        unsigned long long* code1 =
            reinterpret_cast<unsigned long long*>(codes + piece_code_stride + (size_t)v * (cols >> 1)) + b;
        unsigned char* scale1 = scales + piece_scale_stride + (size_t)v * blocks + b;
        float rmax2 = nvfp4_quantize_block16_piece0(vals, rmax, g1, scale1, code1);
        unsigned long long* code2 =
            reinterpret_cast<unsigned long long*>(codes + 2u * piece_code_stride + (size_t)v * (cols >> 1)) + b;
        unsigned char* scale2 = scales + 2u * piece_scale_stride + (size_t)v * blocks + b;
        nvfp4_quantize_block16_final(vals, rmax2, g1, scale2, code2);
    }
}

// Dynamically quantizes `n_vecs` activation vectors of `cols` floats (multiple of 64) into
// 3-piece, 2-scale residual per-16-element NVFP4:
//   - Piece 0 uses `g0 = max(|x|) / (6 * 448)`, capturing outliers and coarse magnitudes.
//   - Pieces 1 & 2 share `g1 = max(|x - q0|) / (6 * 448)`, zooming into small blocks even in
//     the presence of massive outlier channels.
// When `blocks <= blockDim.x` (e.g. `cols <= 4096`), each thread owns one 16-float block and
// keeps the residual in registers across all 3 pieces (single DRAM read of `x`).
// Layout: `codes` is `[3, n_vecs, cols/2]`, `scales` is `[3, n_vecs, cols/16]`,
// `global_scales` is `[n_vecs, 2]` (`[2*v + 0] = g0`, `[2*v + 1] = g1`).
// Grid: (n_vecs, 1, 1), block: (min(256, max(32, cols / 16 rounded to 32)), 1, 1).
extern "C" __global__ void moe_nvfp4_quantize_acts(const float* x, const float* e4m3, unsigned char* codes,
                                                   unsigned char* scales, float* global_scales, unsigned int n_vecs,
                                                   unsigned int cols) {
    (void)e4m3;
    __shared__ float smax[8];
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

    if (blocks <= blockDim.x) {
        // Fast single-pass register-resident path (1 block per thread, 1 DRAM read of `x`).
        float vals[16];
        float bmax = 0.0f;
        bool live = tid < blocks;
        if (live) {
            const float4* xb = reinterpret_cast<const float4*>(xv + 16u * tid);
            float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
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
        for (int o = 16; o > 0; o >>= 1) {
            float other = __shfl_xor_sync(0xffffffffu, wmax, o);
            if (other > wmax) wmax = other;
        }
        if (lane == 0u) smax[warp] = wmax;
        __syncthreads();
        if (tid == 0u) {
            float m = 0.0f;
            for (unsigned int w = 0u; w < n_warps; ++w) {
                if (smax[w] > m) m = smax[w];
            }
            float g0 = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 1.0f;
            smax[0] = g0;
            global_scales[2 * (size_t)v] = g0;
        }
        __syncthreads();
        float g0 = smax[0];

        float rmax = 0.0f;
        if (live) {
            unsigned long long* code0 = reinterpret_cast<unsigned long long*>(codes + (size_t)v * (cols >> 1)) + tid;
            unsigned char* scale0 = scales + (size_t)v * blocks + tid;
            rmax = nvfp4_quantize_block16_piece0(vals, bmax, g0, scale0, code0);
        }
        float wrmax = rmax;
        for (int o = 16; o > 0; o >>= 1) {
            float other = __shfl_xor_sync(0xffffffffu, wrmax, o);
            if (other > wrmax) wrmax = other;
        }
        if (lane == 0u) smax[warp] = wrmax;
        __syncthreads();
        if (tid == 0u) {
            float m1 = 0.0f;
            for (unsigned int w = 0u; w < n_warps; ++w) {
                if (smax[w] > m1) m1 = smax[w];
            }
            float g1 = (m1 > 0.0f) ? (m1 / (6.0f * 448.0f)) : 1.0f;
            smax[0] = g1;
            global_scales[2 * (size_t)v + 1] = g1;
        }
        __syncthreads();
        float g1 = smax[0];

        if (live) {
            unsigned long long* code1 =
                reinterpret_cast<unsigned long long*>(codes + piece_code_stride + (size_t)v * (cols >> 1)) + tid;
            unsigned char* scale1 = scales + piece_scale_stride + (size_t)v * blocks + tid;
            float rmax2 = nvfp4_quantize_block16_piece0(vals, rmax, g1, scale1, code1);
            unsigned long long* code2 =
                reinterpret_cast<unsigned long long*>(codes + 2u * piece_code_stride + (size_t)v * (cols >> 1)) + tid;
            unsigned char* scale2 = scales + 2u * piece_scale_stride + (size_t)v * blocks + tid;
            nvfp4_quantize_block16_final(vals, rmax2, g1, scale2, code2);
        }
        return;
    }

    // Fallback two-pass path for very wide activations (`cols > 4096`).
    float local_max = 0.0f;
    for (unsigned int c = tid; c < cols; c += blockDim.x) {
        float a = fabsf(xv[c]);
        if (a > local_max) local_max = a;
    }
    for (int o = 16; o > 0; o >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, local_max, o);
        if (other > local_max) local_max = other;
    }
    if (lane == 0u) smax[warp] = local_max;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) {
            if (smax[w] > m) m = smax[w];
        }
        float g0 = (m > 0.0f) ? (m / (6.0f * 448.0f)) : 1.0f;
        smax[0] = g0;
        global_scales[2 * (size_t)v] = g0;
    }
    __syncthreads();
    float g0 = smax[0];

    float local_rmax = 0.0f;
    for (unsigned int b = tid; b < blocks; b += blockDim.x) {
        const float4* xb = reinterpret_cast<const float4*>(xv + 16u * b);
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float vals[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                          f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(vals[i]);
            if (a > bmax) bmax = a;
        }
        unsigned long long* code0 = reinterpret_cast<unsigned long long*>(codes + (size_t)v * (cols >> 1)) + b;
        unsigned char* scale0 = scales + (size_t)v * blocks + b;
        float rmax = nvfp4_quantize_block16_piece0(vals, bmax, g0, scale0, code0);
        if (rmax > local_rmax) local_rmax = rmax;
    }
    for (int o = 16; o > 0; o >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, local_rmax, o);
        if (other > local_rmax) local_rmax = other;
    }
    if (lane == 0u) smax[warp] = local_rmax;
    __syncthreads();
    if (tid == 0u) {
        float m1 = 0.0f;
        for (unsigned int w = 0u; w < n_warps; ++w) {
            if (smax[w] > m1) m1 = smax[w];
        }
        float g1 = (m1 > 0.0f) ? (m1 / (6.0f * 448.0f)) : 1.0f;
        smax[0] = g1;
        global_scales[2 * (size_t)v + 1] = g1;
    }
    __syncthreads();
    float g1 = smax[0];

    for (unsigned int b = tid; b < blocks; b += blockDim.x) {
        const float4* xb = reinterpret_cast<const float4*>(xv + 16u * b);
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float res[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                         f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
        float sb0 = decode_e4m3x2(scales[(size_t)v * blocks + b], 0u).x * g0;
        uint2 p0 = reinterpret_cast<const uint2*>(codes + (size_t)v * (cols >> 1))[b];
        float2 q0, q1, q2, q3, q4, q5, q6, q7;
        decode_e2m1x8(p0.x, q0, q1, q2, q3);
        decode_e2m1x8(p0.y, q4, q5, q6, q7);
        res[0] -= q0.x * sb0; res[1] -= q0.y * sb0; res[2] -= q1.x * sb0; res[3] -= q1.y * sb0;
        res[4] -= q2.x * sb0; res[5] -= q2.y * sb0; res[6] -= q3.x * sb0; res[7] -= q3.y * sb0;
        res[8] -= q4.x * sb0; res[9] -= q4.y * sb0; res[10] -= q5.x * sb0; res[11] -= q5.y * sb0;
        res[12] -= q6.x * sb0; res[13] -= q6.y * sb0; res[14] -= q7.x * sb0; res[15] -= q7.y * sb0;
        float rmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(res[i]);
            if (a > rmax) rmax = a;
        }
        unsigned long long* code1 =
            reinterpret_cast<unsigned long long*>(codes + piece_code_stride + (size_t)v * (cols >> 1)) + b;
        unsigned char* scale1 = scales + piece_scale_stride + (size_t)v * blocks + b;
        float rmax2 = nvfp4_quantize_block16_piece0(res, rmax, g1, scale1, code1);
        unsigned long long* code2 =
            reinterpret_cast<unsigned long long*>(codes + 2u * piece_code_stride + (size_t)v * (cols >> 1)) + b;
        unsigned char* scale2 = scales + 2u * piece_scale_stride + (size_t)v * blocks + b;
        nvfp4_quantize_block16_final(res, rmax2, g1, scale2, code2);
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

// 2-stage cp.async CTA-tiled sm_121a NVFP4 block-scaled MMA gate+up+SwiGLU for grouped prefill
// jobs (up to 64 tokens/job) using 3-piece, 2-scale residual activation quantization.
// Each CTA owns a 64-row x up-to-64-token tile across 8 warps (4 M-strips x 2 gate/up warps),
// loading both weight matrices and activations into shared memory once per K-tile and flushing
// coalesced float4 SwiGLU outputs through a shared-memory epilogue.
// Requires `intermediate % 64 == 0` and `cols % 64 == 0`.
// Grid: (n_jobs * (intermediate / 64), 1, 1), block: (256, 1, 1).
struct Nvfp4GateUpStage {
    unsigned int a_codes[2][64][NVFP4_SROW];
    unsigned int a_scales[2][64];
    unsigned int b_codes[NVFP4_ACT_PIECES][64][NVFP4_SROW];
    unsigned int b_scales[NVFP4_ACT_PIECES][64];
};
struct Nvfp4GateUpEpi {
    float gate[32][68];
    float up[32][68];
};
union Nvfp4GateUpSmem {
    Nvfp4GateUpStage st[2];
    Nvfp4GateUpEpi epi;
};

template <unsigned int HALF>
__device__ __forceinline__ void nvfp4_gate_up_epi_half(Nvfp4GateUpEpi& epi, const float d_hi[8][4],
                                                       const float d_lo[8][4], const float s_g0[64],
                                                       const float s_g1[64], const unsigned int s_slots[64],
                                                       float* gated, unsigned int intermediate, unsigned int m_tile,
                                                       unsigned int count, unsigned int n_tiles, unsigned int is_up,
                                                       unsigned int r0_smem, unsigned int r1_smem, unsigned int t,
                                                       unsigned int tid, float s2) {
    constexpr unsigned int n_start = HALF * 32u;
    constexpr unsigned int nt_lo = HALF * 4u;
    unsigned int n_end = count < (n_start + 32u) ? count : (n_start + 32u);
    unsigned int c0_base = t * 2u;
    unsigned int c1_base = c0_base + 1u;
    float (*dst)[68] = is_up ? epi.up : epi.gate;
#pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        constexpr unsigned int nt_off = nt_lo;
        unsigned int nt = nt_off + k;
        if (nt < n_tiles) {
            unsigned int col0 = nt * 8u + c0_base;
            unsigned int col1 = nt * 8u + c1_base;
            if (col0 < n_end) {
                float g0 = s_g0[col0], g1 = s_g1[col0];
                dst[col0 - n_start][r0_smem] = (d_hi[nt_lo + k][0] * g0 + d_lo[nt_lo + k][0] * g1) * s2;
                dst[col0 - n_start][r1_smem] = (d_hi[nt_lo + k][2] * g0 + d_lo[nt_lo + k][2] * g1) * s2;
            }
            if (col1 < n_end) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                dst[col1 - n_start][r0_smem] = (d_hi[nt_lo + k][1] * g0 + d_lo[nt_lo + k][1] * g1) * s2;
                dst[col1 - n_start][r1_smem] = (d_hi[nt_lo + k][3] * g0 + d_lo[nt_lo + k][3] * g1) * s2;
            }
        }
    }
    __syncthreads();

    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    unsigned int local_cnt = n_end - n_start;
    for (unsigned int ln = tid >> 4; ln < local_cnt; ln += 16u) {
        size_t sl = s_slots[n_start + ln];
        float4 gv = *reinterpret_cast<const float4*>(&epi.gate[ln][r_vec]);
        float4 uv = *reinterpret_cast<const float4*>(&epi.up[ln][r_vec]);
        float4 out_v;
        out_v.x = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
        out_v.y = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
        out_v.z = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
        out_v.w = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
        *reinterpret_cast<float4*>(gated + sl * intermediate + row_base) = out_v;
    }
}

extern "C" __global__ void moe_nvfp4_gate_up_mma(const unsigned char* gate_codes, const unsigned char* gate_scales,
                                                 const float* gate_scale2, const unsigned char* up_codes,
                                                 const unsigned char* up_scales, const float* up_scale2,
                                                 const unsigned char* act_codes, const unsigned char* act_scales,
                                                 const float* act_gscales, const unsigned int* jobs, float* gated,
                                                 unsigned int intermediate, unsigned int cols, unsigned int n_vecs,
                                                 unsigned int n_jobs, const unsigned int* d_num_jobs) {
    unsigned int strips64 = intermediate >> 6;
    unsigned int job = blockIdx.x / strips64;
    unsigned int total_jobs = d_num_jobs ? *d_num_jobs : n_jobs;
    if (job >= total_jobs) return;
    unsigned int m_tile = blockIdx.x % strips64;

    __shared__ alignas(16) Nvfp4GateUpSmem smem;
    __shared__ unsigned int s_toks[64];
    __shared__ unsigned int s_slots[64];
    __shared__ float s_g0[64];
    __shared__ float s_g1[64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int m_warp = warp >> 1;
    unsigned int is_up = warp & 1u;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    const unsigned int* rec = jobs + (size_t)job * NVFP4_MMA_JOB_WORDS;
    unsigned int e = rec[0];
    unsigned int count = rec[1];
    unsigned int n_tiles = (count + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    if (tid < 64u) {
        bool live = tid < count;
        unsigned int tok = live ? rec[2u + tid] : 0u;
        s_toks[tid] = tok;
        s_slots[tid] = live ? rec[2u + NVFP4_MMA_VECTORS + tid] : 0u;
        s_g0[tid] = live ? act_gscales[2u * (size_t)tok] : 0.0f;
        s_g1[tid] = live ? act_gscales[2u * (size_t)tok + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t expert_code_stride = (size_t)intermediate * code_row_stride;
    size_t expert_scale_stride = (size_t)intermediate * scale_row_stride;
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
        nvfp4_cp_async_16(&smem.st[st_idx].a_codes[am][ar][ah * 4u], a_row_ptr + coff, true);
        if (b_in_active) {
            nvfp4_cp_async_16(&smem.st[st_idx].b_codes[bp][bn_ld][bh * 4u], b_row_ptr + coff, b_live);
            if (bp == 0u) {
                nvfp4_cp_async_16(&smem.st[st_idx].b_codes[2][bn_ld][bh * 4u],
                                  b_row_ptr + 2u * piece_code_stride + coff, b_live);
            }
        }
        if (sc_need) {
            unsigned int* sc_dst = (sc_grp < 2u) ? &smem.st[st_idx].a_scales[sc_grp][sc_idx]
                                                 : &smem.st[st_idx].b_scales[sc_grp - 2u][sc_idx];
            nvfp4_cp_async_4(sc_dst, sc_ptr + soff, sc_live);
        }
        if (tid < 64u && bs2_need) {
            nvfp4_cp_async_4(&smem.st[st_idx].b_scales[2][tid], bs2_ptr + soff, bs2_live);
        }
        nvfp4_cp_async_commit();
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
            nvfp4_cp_async_wait<1>();
        } else {
            nvfp4_cp_async_wait<0>();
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
                mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1, sa, sb);

                unsigned int b0_1 = smem.st[cur].b_codes[1][bn][t];
                unsigned int b1_1 = smem.st[cur].b_codes[1][bn][4u + t];
                unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn] : 0u;
                mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_1, b1_1, sa,
                                   sb_1);

                unsigned int b0_2 = smem.st[cur].b_codes[2][bn][t];
                unsigned int b1_2 = smem.st[cur].b_codes[2][bn][4u + t];
                unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn] : 0u;
                mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_2, b1_2, sa,
                                   sb_2);
            }
        }
        __syncthreads();
    }

    float s2 = is_up ? up_scale2[e] : gate_scale2[e];
    nvfp4_gate_up_epi_half<0u>(smem.epi, d_hi, d_lo, s_g0, s_g1, s_slots, gated, intermediate, m_tile, count, n_tiles,
                               is_up, r0_smem, r1_smem, t, tid, s2);
    if (count > 32u) {
        __syncthreads();
        nvfp4_gate_up_epi_half<1u>(smem.epi, d_hi, d_lo, s_g0, s_g1, s_slots, gated, intermediate, m_tile, count,
                                   n_tiles, is_up, r0_smem, r1_smem, t, tid, s2);
    }
}

// 2-stage cp.async CTA-tiled sm_121a NVFP4 block-scaled MMA down projection for grouped prefill
// jobs (up to 64 tokens/job) using 3-piece, 2-scale residual activation quantization.
// Each CTA owns a 64-row x up-to-64-token tile across 4 warps (4 M-strips), sharing the
// activation tile across all 4 warps and flushing coalesced float4 outputs through shared memory.
// Requires `rows % 64 == 0` and `cols % 64 == 0`.
// Grid: (n_jobs * (rows / 64), 1, 1), block: (128, 1, 1).
struct Nvfp4DownStage {
    unsigned int a_codes[64][NVFP4_SROW];
    unsigned int a_scales[64];
    unsigned int b_codes[NVFP4_ACT_PIECES][64][NVFP4_SROW];
    unsigned int b_scales[NVFP4_ACT_PIECES][64];
};
union Nvfp4DownSmem {
    Nvfp4DownStage st[2];
    float epi[64][68];
};

extern "C" __global__ void moe_nvfp4_down_mma(const unsigned char* down_codes, const unsigned char* down_scales,
                                              const float* down_scale2, const unsigned char* gated_codes,
                                              const unsigned char* gated_scales, const float* gated_gscales,
                                              const unsigned int* jobs, float* down_out, unsigned int rows,
                                              unsigned int cols, unsigned int n_vecs, unsigned int n_jobs,
                                              const unsigned int* d_num_jobs) {
    unsigned int strips64 = rows >> 6;
    unsigned int job = blockIdx.x / strips64;
    unsigned int total_jobs = d_num_jobs ? *d_num_jobs : n_jobs;
    if (job >= total_jobs) return;
    unsigned int m_tile = blockIdx.x % strips64;

    __shared__ alignas(16) Nvfp4DownSmem smem;
    __shared__ unsigned int s_slots[64];
    __shared__ float s_g0[64];
    __shared__ float s_g1[64];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3u;

    const unsigned int* rec = jobs + (size_t)job * NVFP4_MMA_JOB_WORDS;
    unsigned int e = rec[0];
    unsigned int count = rec[1];
    unsigned int n_tiles = (count + 7u) >> 3;
    unsigned int active_n = n_tiles << 3;

    if (tid < 64u) {
        bool live = tid < count;
        unsigned int sl = live ? rec[2u + NVFP4_MMA_VECTORS + tid] : 0u;
        s_slots[tid] = sl;
        s_g0[tid] = live ? gated_gscales[2u * (size_t)sl] : 0.0f;
        s_g1[tid] = live ? gated_gscales[2u * (size_t)sl + 1u] : 0.0f;
    }
    __syncthreads();

    size_t code_row_stride = cols >> 1;
    size_t scale_row_stride = cols >> 4;
    size_t expert_code_stride = (size_t)rows * code_row_stride;
    size_t expert_scale_stride = (size_t)rows * scale_row_stride;
    size_t piece_code_stride = (size_t)n_vecs * code_row_stride;
    size_t piece_scale_stride = (size_t)n_vecs * scale_row_stride;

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
    const unsigned char* b0_row_ptr = gated_codes + (size_t)s_slots[bn_ld] * code_row_stride + bh * 16u;

    unsigned int sc_half = tid >> 6;
    unsigned int sc_idx = tid & 63u;
    bool sc_b_active = sc_idx < active_n;
    bool sc_b_live = sc_idx < count;
    const unsigned char* as_ptr = (sc_half == 0u) ? (ds_base + (size_t)sc_idx * scale_row_stride) : nullptr;
    const unsigned char* bs_ptr =
        gated_scales + (size_t)sc_half * piece_scale_stride + (size_t)s_slots[sc_idx] * scale_row_stride;

    const unsigned char* bs2_ptr =
        (sc_half == 0u) ? (gated_scales + 2u * piece_scale_stride + (size_t)s_slots[sc_idx] * scale_row_stride)
                        : nullptr;

    auto load_stage = [&](unsigned int st_idx, unsigned int kt) {
        size_t coff = (size_t)kt * 32u;
        size_t soff = (size_t)kt * 4u;
        nvfp4_cp_async_16(&smem.st[st_idx].a_codes[ar][ah * 4u], a_row_ptr + coff, true);
        if (b_in_active) {
            nvfp4_cp_async_16(&smem.st[st_idx].b_codes[0][bn_ld][bh * 4u], b0_row_ptr + coff, b_live);
            nvfp4_cp_async_16(&smem.st[st_idx].b_codes[1][bn_ld][bh * 4u], b0_row_ptr + piece_code_stride + coff,
                              b_live);
            nvfp4_cp_async_16(&smem.st[st_idx].b_codes[2][bn_ld][bh * 4u], b0_row_ptr + 2u * piece_code_stride + coff,
                              b_live);
        }
        if (sc_half == 0u) {
            nvfp4_cp_async_4(&smem.st[st_idx].a_scales[sc_idx], as_ptr + soff, true);
            if (sc_b_active) {
                nvfp4_cp_async_4(&smem.st[st_idx].b_scales[2][sc_idx], bs2_ptr + soff, sc_b_live);
            }
        }
        if (sc_b_active) {
            nvfp4_cp_async_4(&smem.st[st_idx].b_scales[sc_half][sc_idx], bs_ptr + soff, sc_b_live);
        }
        nvfp4_cp_async_commit();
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
            nvfp4_cp_async_wait<1>();
        } else {
            nvfp4_cp_async_wait<0>();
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
                mma_nvfp4_m16n8k64(d_hi[nt][0], d_hi[nt][1], d_hi[nt][2], d_hi[nt][3], a0, a1, a2, a3, b0, b1, sa, sb);

                unsigned int b0_1 = smem.st[cur].b_codes[1][bn][t];
                unsigned int b1_1 = smem.st[cur].b_codes[1][bn][4u + t];
                unsigned int sb_1 = (t == 0u) ? smem.st[cur].b_scales[1][bn] : 0u;
                mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_1, b1_1, sa,
                                   sb_1);

                unsigned int b0_2 = smem.st[cur].b_codes[2][bn][t];
                unsigned int b1_2 = smem.st[cur].b_codes[2][bn][4u + t];
                unsigned int sb_2 = (t == 0u) ? smem.st[cur].b_scales[2][bn] : 0u;
                mma_nvfp4_m16n8k64(d_lo[nt][0], d_lo[nt][1], d_lo[nt][2], d_lo[nt][3], a0, a1, a2, a3, b0_2, b1_2, sa,
                                   sb_2);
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
                float g0 = s_g0[col0], g1 = s_g1[col0];
                smem.epi[col0][r0_smem] = (d_hi[nt][0] * g0 + d_lo[nt][0] * g1) * ds2;
                smem.epi[col0][r1_smem] = (d_hi[nt][2] * g0 + d_lo[nt][2] * g1) * ds2;
            }
            if (col1 < count) {
                float g0 = s_g0[col1], g1 = s_g1[col1];
                smem.epi[col1][r0_smem] = (d_hi[nt][1] * g0 + d_lo[nt][1] * g1) * ds2;
                smem.epi[col1][r1_smem] = (d_hi[nt][3] * g0 + d_lo[nt][3] * g1) * ds2;
            }
        }
    }
    __syncthreads();

    unsigned int r_vec = (tid & 15u) * 4u;
    unsigned int row_base = m_tile * 64u + r_vec;
    for (unsigned int n = tid >> 4; n < count; n += 8u) {
        size_t sl = s_slots[n];
        float4 v = *reinterpret_cast<const float4*>(&smem.epi[n][r_vec]);
        *reinterpret_cast<float4*>(down_out + sl * rows + row_base) = v;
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

// Builds grouped sm_121a FP4 MMA prefill jobs (up to 64 tokens per job, `NVFP4_MMA_JOB_WORDS = 130`
// u32s per job) entirely on the device with zero host syncs using parallel shared-memory histogram
// and scatter.
// Requires `num_experts <= 256` and `batch * top_k <= 8192`.
// Grid: `(1, 1, 1)`, block: `(256, 1, 1)`.
extern "C" __global__ void moe_nvfp4_build_mma_jobs(const unsigned int* expert_ids, unsigned int* jobs,
                                                    unsigned int* d_num_jobs, unsigned int batch, unsigned int top_k,
                                                    unsigned int num_experts) {
    __shared__ unsigned char s_ids[8192];
    __shared__ unsigned int s_cnt[256];
    __shared__ unsigned int s_joff[256];
    __shared__ unsigned int s_pos[256];

    unsigned int tid = threadIdx.x;
    unsigned int total = batch * top_k;
    s_cnt[tid] = 0u;
    s_pos[tid] = 0u;
    __syncthreads();

    for (unsigned int slot = tid; slot < total; slot += blockDim.x) {
        unsigned int e = expert_ids[slot];
        s_ids[slot] = (unsigned char)e;
        atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        unsigned int acc = 0u;
        for (unsigned int i = 0u; i < num_experts; ++i) {
            s_joff[i] = acc;
            acc += (s_cnt[i] + NVFP4_MMA_VECTORS - 1u) / NVFP4_MMA_VECTORS;
        }
        *d_num_jobs = acc;
    }
    __syncthreads();

    if (tid < num_experts) {
        unsigned int rem = s_cnt[tid];
        unsigned int j = s_joff[tid];
        while (rem > 0u) {
            unsigned int take = rem < NVFP4_MMA_VECTORS ? rem : NVFP4_MMA_VECTORS;
            unsigned int* rec = jobs + (size_t)j * NVFP4_MMA_JOB_WORDS;
            rec[0] = tid;
            rec[1] = take;
            rem -= take;
            ++j;
        }
    }

    for (unsigned int slot = tid; slot < total; slot += blockDim.x) {
        unsigned int e = s_ids[slot];
        unsigned int pos = atomicAdd(&s_pos[e], 1u);
        unsigned int j = s_joff[e] + (pos / NVFP4_MMA_VECTORS);
        unsigned int in_job = pos % NVFP4_MMA_VECTORS;
        unsigned int* rec = jobs + (size_t)j * NVFP4_MMA_JOB_WORDS;
        rec[2u + in_job] = slot / top_k;
        rec[2u + NVFP4_MMA_VECTORS + in_job] = slot;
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

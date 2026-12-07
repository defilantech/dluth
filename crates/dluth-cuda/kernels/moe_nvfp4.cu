// Qwen4 GPU-side softmax top-k router and ModelOpt NVFP4 routed mixture-of-experts decode
// kernels. Every sum is f32 and matches the CPU references `dluth_kernels::router::softmax_topk`
// and `dluth_kernels::moe::step_nvfp4`.

#define MAX_ROUTER_EXPERTS 1024
#define MAX_ROUTER_TOPK 64

// Chooses `top_k` experts from `logits[experts]` on the device with Qwen4's rule:
// softmax over every expert, highest `top_k` probabilities (ties go to the lower index),
// sorted in ascending expert order, renormalized to sum to one. Also writes `out_tokens[j] = 0`
// so `moe_gate_up_swiglu` can read the chosen list directly without a host round-trip.
// Launched with 1 block of 256 threads.
extern "C" __global__ void router_softmax_topk(const float* logits, unsigned int* out_tokens, unsigned int* out_ids,
                                               float* out_weights, unsigned int experts, unsigned int top_k) {
    __shared__ float probs[MAX_ROUTER_EXPERTS];
    __shared__ float reduce[256];
    unsigned int tid = threadIdx.x;

    float local_max = -3.402823466e+38f;
    for (unsigned int i = tid; i < experts; i += blockDim.x) {
        float v = logits[i];
        if (v > local_max) local_max = v;
    }
    reduce[tid] = local_max;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && reduce[tid + stride] > reduce[tid]) reduce[tid] = reduce[tid + stride];
        __syncthreads();
    }
    float max_val = reduce[0];

    float local_sum = 0.0f;
    for (unsigned int i = tid; i < experts; i += blockDim.x) {
        float e = expf(logits[i] - max_val);
        probs[i] = e;
        local_sum += e;
    }
    reduce[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) reduce[tid] += reduce[tid + stride];
        __syncthreads();
    }
    float total = reduce[0];

    for (unsigned int i = tid; i < experts; i += blockDim.x) probs[i] /= total;
    __syncthreads();

    if (tid == 0) {
        unsigned int picked[MAX_ROUTER_TOPK];
        float picked_p[MAX_ROUTER_TOPK];
        for (unsigned int s = 0; s < top_k; ++s) {
            unsigned int best_i = 0;
            float best_p = -1.0f;
            for (unsigned int i = 0; i < experts; ++i) {
                float p = probs[i];
                if (p > best_p) {
                    best_p = p;
                    best_i = i;
                }
            }
            picked[s] = best_i;
            picked_p[s] = best_p;
            probs[best_i] = -2.0f;
        }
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
        for (unsigned int s = 0; s < top_k; ++s) {
            out_tokens[s] = 0u;
            out_ids[s] = picked[s];
            out_weights[s] = picked_p[s] / chosen_sum;
        }
    }
}

// One token's NVFP4 gate and up projections for the `top_k` chosen experts, fused with SiLU:
//     gated[m][r] = silu(gate_scale2[e] * (W_gate[e][r] . x)) * (up_scale2[e] * (W_up[e][r] . x))
// `cols` is a multiple of 16; `x` is 16-byte aligned; every expert's code buffer is 8-byte aligned.
// Launched with (blocks(intermediate), top_k, 1), blockDim = (256, 1, 1).
extern "C" __global__ void moe_nvfp4_gate_up_swiglu(const unsigned char* gate_codes, const unsigned char* gate_scales,
                                                    const float* gate_scale2, const unsigned char* up_codes,
                                                    const unsigned char* up_scales, const float* up_scale2,
                                                    const float* e4m3, const float2* pairs, const float* x,
                                                    const unsigned int* expert_ids, float* gated,
                                                    unsigned int intermediate, unsigned int cols, unsigned int segs) {
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    unsigned int m = blockIdx.y;
    unsigned int e = expert_ids[m];
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (row < intermediate) {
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
            const float4* xb = reinterpret_cast<const float4*>(x + 16 * k);
            float4 f0 = xb[0];
            float4 f1 = xb[1];
            float4 f2 = xb[2];
            float4 f3 = xb[3];

            unsigned long long gbits = gc[k];
            float2 gw0 = pairs[(unsigned int)(gbits) & 255u];
            float2 gw1 = pairs[(unsigned int)(gbits >> 8) & 255u];
            float2 gw2 = pairs[(unsigned int)(gbits >> 16) & 255u];
            float2 gw3 = pairs[(unsigned int)(gbits >> 24) & 255u];
            float2 gw4 = pairs[(unsigned int)(gbits >> 32) & 255u];
            float2 gw5 = pairs[(unsigned int)(gbits >> 40) & 255u];
            float2 gw6 = pairs[(unsigned int)(gbits >> 48) & 255u];
            float2 gw7 = pairs[(unsigned int)(gbits >> 56) & 255u];
            float pg = (gw0.x * f0.x + gw0.y * f0.y + gw1.x * f0.z + gw1.y * f0.w)
                     + (gw2.x * f1.x + gw2.y * f1.y + gw3.x * f1.z + gw3.y * f1.w)
                     + (gw4.x * f2.x + gw4.y * f2.y + gw5.x * f2.z + gw5.y * f2.w)
                     + (gw6.x * f3.x + gw6.y * f3.y + gw7.x * f3.z + gw7.y * f3.w);
            acc_g += pg * e4m3[gs[k]];

            unsigned long long ubits = uc[k];
            float2 uw0 = pairs[(unsigned int)(ubits) & 255u];
            float2 uw1 = pairs[(unsigned int)(ubits >> 8) & 255u];
            float2 uw2 = pairs[(unsigned int)(ubits >> 16) & 255u];
            float2 uw3 = pairs[(unsigned int)(ubits >> 24) & 255u];
            float2 uw4 = pairs[(unsigned int)(ubits >> 32) & 255u];
            float2 uw5 = pairs[(unsigned int)(ubits >> 40) & 255u];
            float2 uw6 = pairs[(unsigned int)(ubits >> 48) & 255u];
            float2 uw7 = pairs[(unsigned int)(ubits >> 56) & 255u];
            float pu = (uw0.x * f0.x + uw0.y * f0.y + uw1.x * f0.z + uw1.y * f0.w)
                     + (uw2.x * f1.x + uw2.y * f1.y + uw3.x * f1.z + uw3.y * f1.w)
                     + (uw4.x * f2.x + uw4.y * f2.y + uw5.x * f2.z + uw5.y * f2.w)
                     + (uw6.x * f3.x + uw6.y * f3.y + uw7.x * f3.z + uw7.y * f3.w);
            acc_u += pu * e4m3[us[k]];
        }
    }
    for (unsigned int offset = segs / 2; offset > 0; offset /= 2) {
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, offset);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, offset);
    }
    if (seg == 0 && row < intermediate) {
        float g = acc_g * gate_scale2[e];
        float u = acc_u * up_scale2[e];
        gated[(size_t)m * intermediate + row] = (g / (1.0f + expf(-g))) * u;
    }
}

// One token's NVFP4 down projections for the `top_k` chosen experts, weighted and summed:
//     out[r] = sum over j of expert_weights[j] * (down_scale2[e] * (W_down[e][r] . gated[j]))
// `cols` (intermediate) is a multiple of 16.
// Launched with (blocks(rows), 1, 1), blockDim = (256, 1, 1).
extern "C" __global__ void moe_nvfp4_down_sum(const unsigned char* down_codes, const unsigned char* down_scales,
                                              const float* down_scale2, const float* e4m3, const float2* pairs,
                                              const float* gated, const unsigned int* expert_ids,
                                              const float* expert_weights, float* out, unsigned int rows,
                                              unsigned int cols, unsigned int top_k, unsigned int segs) {
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    unsigned int blocks = cols / 16;
    size_t expert_code_stride = (size_t)rows * (cols / 2);
    size_t expert_scale_stride = (size_t)rows * blocks;
    float total = 0.0f;
    for (unsigned int j = 0; j < top_k; ++j) {
        unsigned int e = expert_ids[j];
        float acc = 0.0f;
        if (row < rows) {
            const unsigned long long* dc = reinterpret_cast<const unsigned long long*>(
                down_codes + (size_t)e * expert_code_stride + (size_t)row * (cols / 2));
            const unsigned char* ds = down_scales + (size_t)e * expert_scale_stride + (size_t)row * blocks;
            const float* gv = gated + (size_t)j * cols;
            for (unsigned int k = seg; k < blocks; k += segs) {
                const float4* gb = reinterpret_cast<const float4*>(gv + 16 * k);
                float4 f0 = gb[0];
                float4 f1 = gb[1];
                float4 f2 = gb[2];
                float4 f3 = gb[3];
                unsigned long long dbits = dc[k];
                float2 dw0 = pairs[(unsigned int)(dbits) & 255u];
                float2 dw1 = pairs[(unsigned int)(dbits >> 8) & 255u];
                float2 dw2 = pairs[(unsigned int)(dbits >> 16) & 255u];
                float2 dw3 = pairs[(unsigned int)(dbits >> 24) & 255u];
                float2 dw4 = pairs[(unsigned int)(dbits >> 32) & 255u];
                float2 dw5 = pairs[(unsigned int)(dbits >> 40) & 255u];
                float2 dw6 = pairs[(unsigned int)(dbits >> 48) & 255u];
                float2 dw7 = pairs[(unsigned int)(dbits >> 56) & 255u];
                float p = (dw0.x * f0.x + dw0.y * f0.y + dw1.x * f0.z + dw1.y * f0.w)
                        + (dw2.x * f1.x + dw2.y * f1.y + dw3.x * f1.z + dw3.y * f1.w)
                        + (dw4.x * f2.x + dw4.y * f2.y + dw5.x * f2.z + dw5.y * f2.w)
                        + (dw6.x * f3.x + dw6.y * f3.y + dw7.x * f3.z + dw7.y * f3.w);
                acc += p * e4m3[ds[k]];
            }
        }
        for (unsigned int offset = segs / 2; offset > 0; offset /= 2)
            acc += __shfl_xor_sync(0xffffffffu, acc, offset);
        total += expert_weights[j] * (acc * down_scale2[e]);
    }
    if (seg == 0 && row < rows) out[row] = total;
}

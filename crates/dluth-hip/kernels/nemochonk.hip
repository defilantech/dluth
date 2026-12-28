// AOT HIP kernels for Mistral 5 Nano / NemoChonk on AMD Strix Halo (gfx1151, Wave32).
//
// Compiled ahead of time into `kernels.hsaco` by `build.rs`. Every kernel runs in Wave32
// (`WARP_SIZE = 32`) using FP32 accumulation to match the CPU reference oracle in
// `dluth-kernels::nemochonk`.

#include <stdint.h>
#include <math.h>

namespace nemochonk_hip {

constexpr int WARP = 32;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float sigmoidf_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf_f32(float x) {
    return x * sigmoidf_f32(x);
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale, float inv_clamp) {
    float c = clamp_scale * tanhf(x * inv_clamp);
    float r = (c > 0.0f) ? c : 0.0f;
    return r * r;
}

__device__ __forceinline__ float e2m1_to_f32(uint32_t code) {
    static constexpr float LUT[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return LUT[code & 0xFu];
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t code) {
    if (code == 0) return __uint_as_float(0x00400000u); // 2^-127
    if (code == 255) return __uint_as_float(0x7FC00000u); // NaN
    return __uint_as_float(static_cast<uint32_t>(code) << 23);
}

__device__ __forceinline__ float f32_to_e4m3_dequant(float v) {
    // Round-to-nearest-even to OCP FP8 E4M3 (max 448.0), then decode back to f32.
    const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    uint32_t bits = __float_as_uint(clamped);
    uint32_t sign = bits & 0x80000000u;
    float av = fabsf(clamped);
    if (av == 0.0f) return __uint_as_float(sign);
    // Normal E4M3 range: [2^-6, 448], subnormal step: 2^-9.
    if (av < (1.0f / 64.0f)) {
        // Subnormal: multiples of 2^-9 (0..7).
        float scaled = av * 512.0f;
        int m = static_cast<int>(rintf(scaled));
        if (m >= 8) {
            return __uint_as_float(sign | __float_as_uint(1.0f / 64.0f));
        }
        return __uint_as_float(sign | __float_as_uint(static_cast<float>(m) * (1.0f / 512.0f)));
    }
    uint32_t abits = __float_as_uint(av);
    // Keep 3 mantissa bits with round-to-nearest-even (bit 20 is LSB of 3-bit mantissa).
    uint32_t lsb = (abits >> 20) & 1u;
    uint32_t rounded = (abits + 0x0007FFFFu + lsb) & 0xFFF00000u;
    float out = __uint_as_float(rounded);
    if (out > 448.0f) out = 448.0f;
    return sign ? -out : out;
}

__device__ __forceinline__ float ue8m0_ceil_scale(float raw_scale) {
    if (raw_scale <= 0.0f) return 0.0f;
    uint32_t bits = __float_as_uint(raw_scale);
    uint32_t exp = ((bits + 0x007FFFFFu) & 0x7F800000u) >> 23;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return __uint_as_float(exp << 23);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, WARP);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down(v, offset, WARP));
    }
    return v;
}

} // namespace nemochonk_hip

using namespace nemochonk_hip;

// 1. Read BF16 token embedding row `token_id` and broadcast into `streams[num_streams, dim]`.
extern "C" __global__ void nemochonk_embed_broadcast_bf16(
    const uint16_t* __restrict__ table,
    float* __restrict__ streams,
    uint32_t token_id,
    uint32_t num_streams,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float v = bf16_to_f32(table[static_cast<uint64_t>(token_id) * dim + i]);
    for (uint32_t s = 0; s < num_streams; ++s) {
        streams[static_cast<uint64_t>(s) * dim + i] = v;
    }
}

// 2. Fused wide_residual_read + rmsnorm: 1 workgroup of 256 threads (8 waves).
extern "C" __global__ void nemochonk_wide_read_rmsnorm(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t num_streams,
    uint32_t dim,
    float eps
) {
    __shared__ float sh_factors[16];
    __shared__ float sh_warp[8];
    uint32_t tid = threadIdx.x;
    if (tid < num_streams) {
        sh_factors[tid] = sigmoidf_f32(read_logit[tid]);
    }
    __syncthreads();

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < num_streams; ++s) {
            acc += sh_factors[s] * streams[static_cast<uint64_t>(s) * dim + i];
        }
        out[i] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if ((tid & 31u) == 0u) sh_warp[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_warp[w];
        sh_warp[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float scale = sh_warp[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out[i] = out[i] * scale * norm_w[i];
    }
}

// 3. In-place wide_residual_write (optionally adding `extra_update` when non-null).
extern "C" __global__ void nemochonk_wide_write(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t num_streams,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float u = update[i];
    if (extra_update != nullptr) {
        u += extra_update[i];
    }
    for (uint32_t s = 0; s < num_streams; ++s) {
        float w = 2.0f * sigmoidf_f32(write_logit[s]);
        float r = 1.0f - max_forget * sigmoidf_f32(-retention_logit[s]);
        uint64_t off = static_cast<uint64_t>(s) * dim + i;
        streams[off] = streams[off] * r + u * w;
    }
}

// 4. Wave32 BF16 matvec (4 waves = 4 rows per workgroup, 16-byte coalesced uint4 loads).
//    When `apply_clamped_relu2 != 0`, applies `relu(clamp_scale * tanh(val / clamp_scale))^2`.
extern "C" __global__ void nemochonk_matvec_bf16(
    const uint16_t* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    if (row >= rows) return;

    const uint16_t* row_ptr = weight + static_cast<uint64_t>(row) * cols;
    float acc = 0.0f;

    if ((cols & 7u) == 0u && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u)) {
        const uint4* w4 = reinterpret_cast<const uint4*>(row_ptr);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        uint32_t nvec = cols >> 3; // 8 BF16s per uint4
        for (uint32_t k = lane; k < nvec; k += WARP) {
            uint4 pack = w4[k];
            float4 xa = x4[k * 2u];
            float4 xb = x4[k * 2u + 1u];
            acc += bf16_to_f32(pack.x & 0xFFFFu) * xa.x;
            acc += bf16_to_f32(pack.x >> 16) * xa.y;
            acc += bf16_to_f32(pack.y & 0xFFFFu) * xa.z;
            acc += bf16_to_f32(pack.y >> 16) * xa.w;
            acc += bf16_to_f32(pack.z & 0xFFFFu) * xb.x;
            acc += bf16_to_f32(pack.z >> 16) * xb.y;
            acc += bf16_to_f32(pack.w & 0xFFFFu) * xb.z;
            acc += bf16_to_f32(pack.w >> 16) * xb.w;
        }
    } else {
        for (uint32_t k = lane; k < cols; k += WARP) {
            acc += bf16_to_f32(row_ptr[k]) * x[k];
        }
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        if (apply_clamped_relu2 != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[row] = acc;
    }
}

// 5. GDP causal depthwise conv1d + SiLU, updating rolling history `[channels, kernel - 1]`.
extern "C" __global__ void nemochonk_gdp_conv1d_silu(
    float* __restrict__ history,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    uint32_t channels,
    uint32_t kernel
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint32_t taps = kernel - 1u;
    const float* w = weight + static_cast<uint64_t>(c) * kernel;
    float* h = history + static_cast<uint64_t>(c) * taps;
    float xc = x[c];
    float sum = w[kernel - 1u] * xc;
    for (uint32_t j = 0; j < taps; ++j) {
        sum += w[j] * h[j];
    }
    out[c] = siluf_f32(sum);
    if (taps > 0u) {
        for (uint32_t j = 0; j + 1u < taps; ++j) {
            h[j] = h[j + 1u];
        }
        h[taps - 1u] = xc;
    }
}

// 6. Fused GDP recurrent state update (decay on step 0 + `num_householder` delta updates +
//    readout after last) + Mamba2 post-gate per-head RMSNorm (`RMSNorm(out * silu(gate))`).
//    Grid: (heads_v, 1, 1), Block: (256, 1, 1) (8 waves per value head).
extern "C" __global__ void nemochonk_gdp_recurrent_norm(
    float* __restrict__ recurrent,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ decay_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    float* __restrict__ normed_out,
    uint32_t heads_qk,
    uint32_t heads_v,
    uint32_t qk_dim,
    uint32_t v_dim,
    uint32_t num_householder,
    float norm_eps
) {
    uint32_t hv = blockIdx.x;
    if (hv >= heads_v) return;
    uint32_t ratio = heads_v / heads_qk;
    uint32_t hk = hv / ratio;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    constexpr uint32_t NWAVES = 8u;

    __shared__ float sh_vec[256];   // holds k_hat or q_hat (qk_dim <= 256)
    __shared__ float sh_gated[256]; // holds gated output (v_dim <= 256)
    __shared__ float sh_red[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;

    float* S = recurrent + static_cast<uint64_t>(hv) * v_dim * qk_dim;

    if (tid == 0u) {
        float g = -expf(a_log[hv]) * softplus_f32(decay_raw[hv] + dt_bias[hv]);
        sh_decay = expf(g);
    }
    __syncthreads();

    // Decay state ONCE before Householder update 0.
    float decay = sh_decay;
    uint32_t s_elems = v_dim * qk_dim;
    for (uint32_t idx = tid; idx < s_elems; idx += blockDim.x) {
        S[idx] *= decay;
    }
    __syncthreads();

    for (uint32_t u = 0; u < num_householder; ++u) {
        uint32_t k_off = (hk * num_householder + u) * qk_dim;
        uint32_t v_off = (hv * num_householder + u) * v_dim;

        // L2-normalize k[hk, u] into sh_vec (eps = 1e-6).
        float k_ss = 0.0f;
        for (uint32_t dk = tid; dk < qk_dim; dk += blockDim.x) {
            float kv = k[k_off + dk];
            sh_vec[dk] = kv;
            k_ss += kv * kv;
        }
        k_ss = warp_sum(k_ss);
        if (lane == 0u) sh_red[wave] = k_ss;
        __syncthreads();
        if (tid == 0u) {
            float total = 0.0f;
            for (uint32_t w = 0; w < NWAVES; ++w) total += sh_red[w];
            sh_red[0] = rsqrtf(total + 1e-6f);
            sh_beta = sigmoidf_f32(beta_raw[hv * num_householder + u]);
        }
        __syncthreads();
        float inv_k = sh_red[0];
        float beta = sh_beta;
        for (uint32_t dk = tid; dk < qk_dim; dk += blockDim.x) {
            sh_vec[dk] *= inv_k;
        }
        __syncthreads();

        // Each wave updates a strided subset of dv rows of S[dv, 0..qk_dim].
        for (uint32_t dv = wave; dv < v_dim; dv += NWAVES) {
            float* row = S + static_cast<uint64_t>(dv) * qk_dim;
            float v_pred = 0.0f;
            for (uint32_t dk = lane; dk < qk_dim; dk += WARP) {
                v_pred += row[dk] * sh_vec[dk];
            }
            v_pred = warp_sum(v_pred);
            float delta = __shfl(beta * (v[v_off + dv] - v_pred), 0, WARP);
            for (uint32_t dk = lane; dk < qk_dim; dk += WARP) {
                row[dk] += delta * sh_vec[dk];
            }
        }
        __syncthreads();
    }

    // L2-normalize q[hk] scaled by qk_dim^-0.5 into sh_vec.
    uint32_t q_off = hk * qk_dim;
    float q_ss = 0.0f;
    for (uint32_t dk = tid; dk < qk_dim; dk += blockDim.x) {
        float qv = q[q_off + dk];
        sh_vec[dk] = qv;
        q_ss += qv * qv;
    }
    q_ss = warp_sum(q_ss);
    if (lane == 0u) sh_red[wave] = q_ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < NWAVES; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total + 1e-6f) * rsqrtf(static_cast<float>(qk_dim));
    }
    __syncthreads();
    float inv_q = sh_red[0];
    for (uint32_t dk = tid; dk < qk_dim; dk += blockDim.x) {
        sh_vec[dk] *= inv_q;
    }
    __syncthreads();

    // Readout S @ q_hat and apply Mamba2 SiLU gate BEFORE RMSNorm.
    uint32_t o_base = hv * v_dim;
    for (uint32_t dv = wave; dv < v_dim; dv += NWAVES) {
        const float* row = S + static_cast<uint64_t>(dv) * qk_dim;
        float acc = 0.0f;
        for (uint32_t dk = lane; dk < qk_dim; dk += WARP) {
            acc += row[dk] * sh_vec[dk];
        }
        acc = warp_sum(acc);
        if (lane == 0u) {
            sh_gated[dv] = acc * siluf_f32(gate[o_base + dv]);
        }
    }
    __syncthreads();

    // Per-head RMSNorm with o_norm_w[hv].
    float o_ss = 0.0f;
    for (uint32_t dv = tid; dv < v_dim; dv += blockDim.x) {
        float gv = sh_gated[dv];
        o_ss += gv * gv;
    }
    o_ss = warp_sum(o_ss);
    if (lane == 0u) sh_red[wave] = o_ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < NWAVES; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(v_dim) + norm_eps);
    }
    __syncthreads();
    float o_scale = sh_red[0];
    for (uint32_t dv = tid; dv < v_dim; dv += blockDim.x) {
        normed_out[o_base + dv] = sh_gated[dv] * o_scale * o_norm_w[o_base + dv];
    }
}

// 7. Standard LayerNorm with weight and bias (1 workgroup of 256 threads).
extern "C" __global__ void nemochonk_layernorm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    uint32_t dim,
    float eps
) {
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) sum += x[i];
    sum = warp_sum(sum);
    if (lane == 0u) sh_red[wave] = sum;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_red[w];
        sh_red[0] = total / static_cast<float>(dim);
    }
    __syncthreads();
    float mean = sh_red[0];

    float var = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float d = x[i] - mean;
        var += d * d;
    }
    var = warp_sum(var);
    if (lane == 0u) sh_red[wave] = var;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_std = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

// 8. Optional per-group (128) FP8 E4M3 + UE8M0 quantize/dequantize in place.
//    Grid: (num_groups, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void nemochonk_fp8_roundtrip_128(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t num_groups,
    float amax_floor
) {
    uint32_t g = blockIdx.x;
    if (g >= num_groups) return;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float sh_max[4];

    float v = src[g * 128u + tid];
    float m = warp_max(fabsf(v));
    if (lane == 0u) sh_max[wave] = m;
    __syncthreads();
    if (tid == 0u) {
        float amax = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
        amax = fmaxf(amax, amax_floor);
        sh_max[0] = (amax == 0.0f) ? 0.0f : ue8m0_ceil_scale(amax / 448.0f);
    }
    __syncthreads();
    float scale = sh_max[0];
    if (scale == 0.0f) {
        dst[g * 128u + tid] = 0.0f;
    } else {
        dst[g * 128u + tid] = f32_to_e4m3_dequant(v / scale) * scale;
    }
}

// 9. DSA lightning indexer: score every causal position `0..seq_len` (when `seq_len > topk`).
//    Grid: (ceil(seq_len / 4), 1, 1), Block: (128, 1, 1) (1 wave per position `t`).
extern "C" __global__ void nemochonk_dsa_indexer_scores(
    const float* __restrict__ idx_q,
    const float* __restrict__ idx_w,
    const float* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    uint32_t seq_len,
    uint32_t n_heads,
    uint32_t head_dim,
    float w_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t t = blockIdx.x * 4u + wave;
    if (t >= seq_len) return;

    const float* kt = idx_k_cache + static_cast<uint64_t>(t) * head_dim;
    float total = 0.0f;
    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* qh = idx_q + static_cast<uint64_t>(h) * head_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += WARP) {
            dot += qh[d] * kt[d];
        }
        dot = warp_sum(dot);
        if (lane == 0u && dot > 0.0f) {
            total += (idx_w[h] * w_scale) * dot;
        }
    }
    if (lane == 0u) {
        scores[t] = total;
    }
}

// 10. DSA top-k selection on GPU (single block for simplicity and determinism; handles
//     `seq_len <= topk` in O(seq_len) and `seq_len > topk` cleanly).
extern "C" __global__ void nemochonk_dsa_select_topk(
    const float* __restrict__ scores,
    uint32_t* __restrict__ selected,
    uint32_t seq_len,
    uint32_t topk
) {
    uint32_t tid = threadIdx.x;
    if (seq_len <= topk) {
        for (uint32_t i = tid; i < seq_len; i += blockDim.x) {
            selected[i] = i;
        }
        return;
    }
    // Single-block exact top-k selection (highest score, tie-break lower position).
    // Uses iterative parallel max reduction across 256 threads (`topk` <= 2048).
    __shared__ float sh_val[8];
    __shared__ uint32_t sh_idx[8];
    __shared__ float sh_best_v;
    __shared__ uint32_t sh_best_i;

    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    // Track already-picked threshold: pick k-th highest strictly in order without mutating `scores`.
    float prev_v = INFINITY;
    uint32_t prev_i = 0u;
    for (uint32_t k = 0; k < topk; ++k) {
        float best_v = -INFINITY;
        uint32_t best_i = 0xFFFFFFFFu;
        for (uint32_t t = tid; t < seq_len; t += blockDim.x) {
            float v = scores[t];
            // Strictly after (prev_v, prev_i) in descending-score, ascending-index order.
            bool eligible = (k == 0u) || (v < prev_v) || (v == prev_v && t > prev_i);
            if (eligible && (v > best_v || (v == best_v && t < best_i))) {
                best_v = v;
                best_i = t;
            }
        }
        // Wave reduce (best_v, best_i).
        for (int off = WARP / 2; off > 0; off >>= 1) {
            float ov = __shfl_down(best_v, off, WARP);
            uint32_t oi = __shfl_down(best_i, off, WARP);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sh_val[wave] = best_v;
            sh_idx[wave] = best_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t w = 0; w < 8u; ++w) {
                if (sh_val[w] > bv || (sh_val[w] == bv && sh_idx[w] < bi)) {
                    bv = sh_val[w];
                    bi = sh_idx[w];
                }
            }
            sh_best_v = bv;
            sh_best_i = bi;
            selected[k] = bi;
        }
        __syncthreads();
        prev_v = sh_best_v;
        prev_i = sh_best_i;
    }
}

// 11. Sparse MQA attention over `selected[0..n_sel]` positions.
//     Grid: (n_heads, 1, 1), Block: (256, 1, 1) (8 waves cooperate across `n_sel` positions).
extern "C" __global__ void nemochonk_sparse_mqa(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const uint32_t* __restrict__ selected,
    float* __restrict__ out,
    uint32_t n_sel,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim
) {
    uint32_t hq = blockIdx.x;
    if (hq >= n_heads) return;
    uint32_t ratio = n_heads / n_kv_heads;
    uint32_t hkv = hq / ratio;
    uint32_t kv_stride = n_kv_heads * head_dim;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    constexpr uint32_t NWAVES = 8u;

    __shared__ float sh_q[256];      // head_dim <= 256
    __shared__ float sh_max[NWAVES];
    __shared__ float sh_sum[NWAVES];
    __shared__ float sh_out[NWAVES * 256];

    float scale = rsqrtf(static_cast<float>(head_dim));
    const float* qh = q + static_cast<uint64_t>(hq) * head_dim;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        sh_q[d] = qh[d] * scale;
    }
    for (uint32_t d = lane; d < head_dim; d += WARP) {
        sh_out[wave * head_dim + d] = 0.0f;
    }
    __syncthreads();

    // Online softmax per wave over its strided slice of `selected[0..n_sel]`.
    float m = -INFINITY;
    float l = 0.0f;
    for (uint32_t s = wave; s < n_sel; s += NWAVES) {
        uint32_t pos = selected[s];
        const float* kh = k_cache + static_cast<uint64_t>(pos) * kv_stride + hkv * head_dim;
        const float* vh = v_cache + static_cast<uint64_t>(pos) * kv_stride + hkv * head_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += WARP) {
            dot += sh_q[d] * kh[d];
        }
        dot = warp_sum(dot);
        float score = __shfl(dot, 0, WARP);
        float m_new = fmaxf(m, score);
        float alpha = (l == 0.0f) ? 0.0f : expf(m - m_new);
        float p = expf(score - m_new);
        for (uint32_t d = lane; d < head_dim; d += WARP) {
            sh_out[wave * head_dim + d] = sh_out[wave * head_dim + d] * alpha + p * vh[d];
        }
        l = l * alpha + p;
        m = m_new;
    }
    if (lane == 0u) {
        sh_max[wave] = m;
        sh_sum[wave] = l;
    }
    __syncthreads();

    // Merge the 8 wave accumulators.
    if (tid == 0u) {
        float gm = -INFINITY;
        for (uint32_t w = 0; w < NWAVES; ++w) gm = fmaxf(gm, sh_max[w]);
        float gl = 0.0f;
        for (uint32_t w = 0; w < NWAVES; ++w) {
            float factor = (sh_sum[w] == 0.0f) ? 0.0f : expf(sh_max[w] - gm);
            sh_max[w] = factor;
            gl += sh_sum[w] * factor;
        }
        sh_sum[0] = 1.0f / gl;
    }
    __syncthreads();

    float inv_gl = sh_sum[0];
    float* oh = out + static_cast<uint64_t>(hq) * head_dim;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t w = 0; w < NWAVES; ++w) {
            acc += sh_out[w * head_dim + d] * sh_max[w];
        }
        oh[d] = acc * inv_gl;
    }
}

// 12. NORMALIZED_SIGMOID + score-space bias MoE router (1 workgroup of 256 threads).
//     Outputs `topk_ids[top_k]` and `topk_weights[top_k]` directly in device memory.
extern "C" __global__ void nemochonk_sigmoid_score_bias_route(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t num_experts,
    uint32_t top_k,
    float routed_scale
) {
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float sh_val[8];
    __shared__ uint32_t sh_idx[8];
    __shared__ float sh_best_v;
    __shared__ uint32_t sh_best_i;
    __shared__ float sh_w[32];

    float prev_v = INFINITY;
    uint32_t prev_i = 0u;
    for (uint32_t k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        uint32_t best_i = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < num_experts; e += blockDim.x) {
            float key = sigmoidf_f32(logits[e]) + bias[e];
            if (isnan(key)) key = INFINITY;
            bool eligible = (k == 0u) || (key < prev_v) || (key == prev_v && e > prev_i);
            if (eligible && (key > best_v || (key == best_v && e < best_i))) {
                best_v = key;
                best_i = e;
            }
        }
        for (int off = WARP / 2; off > 0; off >>= 1) {
            float ov = __shfl_down(best_v, off, WARP);
            uint32_t oi = __shfl_down(best_i, off, WARP);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sh_val[wave] = best_v;
            sh_idx[wave] = best_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t w = 0; w < 8u; ++w) {
                if (sh_val[w] > bv || (sh_val[w] == bv && sh_idx[w] < bi)) {
                    bv = sh_val[w];
                    bi = sh_idx[w];
                }
            }
            sh_best_v = bv;
            sh_best_i = bi;
            topk_ids[k] = bi;
            sh_w[k] = sigmoidf_f32(logits[bi]);
        }
        __syncthreads();
        prev_v = sh_best_v;
        prev_i = sh_best_i;
    }

    if (tid == 0u) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) sum += sh_w[k];
        float scale = routed_scale / sum;
        for (uint32_t k = 0; k < top_k; ++k) {
            topk_weights[k] = sh_w[k] * scale;
        }
    }
}

// 13. Batched MoE MXFP4 GEMV across all `top_k` chosen experts in one launch!
//     Grid: (ceil(rows / 4), top_k, 1), Block: (128, 1, 1) (1 wave = 1 output row).
//     - `x_is_per_slot == 0`: reads shared `x[0..cols]` (for w1);
//     - `x_is_per_slot != 0`: reads `x[slot * cols .. (slot+1) * cols]` (for w2).
extern "C" __global__ void nemochonk_moe_mxfp4_matvec(
    const uint8_t* __restrict__ all_codes,
    const uint8_t* __restrict__ all_scales,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t slot = blockIdx.y;
    if (row >= rows) return;

    uint32_t eid = topk_ids[slot];
    uint64_t code_row_bytes = cols >> 1;
    uint64_t scale_row_bytes = cols >> 5;
    const uint8_t* row_codes =
        all_codes + (static_cast<uint64_t>(eid) * rows + row) * code_row_bytes;
    const uint8_t* row_scales =
        all_scales + (static_cast<uint64_t>(eid) * rows + row) * scale_row_bytes;
    const float* x_ptr = x_is_per_slot ? (x + static_cast<uint64_t>(slot) * cols) : x;

    uint32_t num_blocks = cols >> 5; // 32 weights per MXFP4 block
    float acc = 0.0f;
    // Each lane processes whole 32-weight MXFP4 blocks (16 code bytes = one uint4 load!).
    const uint4* codes_v4 = reinterpret_cast<const uint4*>(row_codes);
    const float4* x_v4 = reinterpret_cast<const float4*>(x_ptr);
    for (uint32_t b = lane; b < num_blocks; b += WARP) {
        float sc = e8m0_to_f32(row_scales[b]);
        uint4 pack = codes_v4[b];
        uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        float partial = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            uint32_t u = words[w];
            float4 xa = x_v4[b * 8u + w * 2u];
            float4 xb = x_v4[b * 8u + w * 2u + 1u];
            partial += e2m1_to_f32(u & 0xFu) * xa.x;
            partial += e2m1_to_f32((u >> 4) & 0xFu) * xa.y;
            partial += e2m1_to_f32((u >> 8) & 0xFu) * xa.z;
            partial += e2m1_to_f32((u >> 12) & 0xFu) * xa.w;
            partial += e2m1_to_f32((u >> 16) & 0xFu) * xb.x;
            partial += e2m1_to_f32((u >> 20) & 0xFu) * xb.y;
            partial += e2m1_to_f32((u >> 24) & 0xFu) * xb.z;
            partial += e2m1_to_f32((u >> 28) & 0xFu) * xb.w;
        }
        acc += partial * sc;
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        if (apply_clamped_relu2 != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[static_cast<uint64_t>(slot) * rows + row] = acc;
    }
}

// 14. Batched MoE BF16 GEMV across `top_k` chosen experts (for BF16 checkpoints / fixtures).
extern "C" __global__ void nemochonk_moe_bf16_matvec(
    const uint16_t* __restrict__ all_weights,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t slot = blockIdx.y;
    if (row >= rows) return;

    uint32_t eid = topk_ids[slot];
    const uint16_t* row_ptr = all_weights + (static_cast<uint64_t>(eid) * rows + row) * cols;
    const float* x_ptr = x_is_per_slot ? (x + static_cast<uint64_t>(slot) * cols) : x;

    float acc = 0.0f;
    for (uint32_t k = lane; k < cols; k += WARP) {
        acc += bf16_to_f32(row_ptr[k]) * x_ptr[k];
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        if (apply_clamped_relu2 != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[static_cast<uint64_t>(slot) * rows + row] = acc;
    }
}

// 15. Weighted sum across `top_k` expert outputs + RMSNorm (`routed_expert_norm`).
//     1 workgroup of 256 threads over `latent_dim`.
extern "C" __global__ void nemochonk_moe_reduce_rmsnorm(
    const float* __restrict__ slot_outs,
    const float* __restrict__ topk_weights,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t top_k,
    uint32_t latent_dim,
    float eps
) {
    __shared__ float sh_w[32];
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    if (tid < top_k) sh_w[tid] = topk_weights[tid];
    __syncthreads();

    float ss = 0.0f;
    for (uint32_t i = tid; i < latent_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            acc += sh_w[k] * slot_outs[static_cast<uint64_t>(k) * latent_dim + i];
        }
        out[i] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if (lane == 0u) sh_red[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(latent_dim) + eps);
    }
    __syncthreads();
    float scale = sh_red[0];
    for (uint32_t i = tid; i < latent_dim; i += blockDim.x) {
        out[i] = out[i] * scale * norm_w[i];
    }
}

// 16. Device-side argmax over `[vocab_size]` FP32 logits (writes single uint32 token id).
//     1 workgroup of 256 threads (avoids 1 MB D2H copy when only the greedy token is needed).
extern "C" __global__ void nemochonk_argmax(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_token,
    uint32_t vocab_size
) {
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float sh_v[8];
    __shared__ uint32_t sh_i[8];

    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = WARP / 2; off > 0; off >>= 1) {
        float ov = __shfl_down(best_v, off, WARP);
        uint32_t oi = __shfl_down(best_i, off, WARP);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sh_v[wave] = best_v;
        sh_i[wave] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = -INFINITY;
        uint32_t bi = 0u;
        for (uint32_t w = 0; w < 8u; ++w) {
            if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {
                bv = sh_v[w];
                bi = sh_i[w];
            }
        }
        *out_token = bi;
    }
}

// ============================================================================
// Batched (prefill + MTP verification) and MTP-specific Wave32 kernels
// ============================================================================

// 17. Batched BF16 embedding lookup broadcast across `num_streams` wide-residual streams.
//     Grid: (ceil(dim / 256), batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_embed_broadcast_bf16_batch(
    const uint16_t* __restrict__ tok_embeddings,
    const uint32_t* __restrict__ token_ids,
    float* __restrict__ streams,
    uint32_t batch,
    uint32_t num_streams,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (i >= dim || b >= batch) return;
    uint32_t tid = token_ids[b];
    float v = bf16_to_f32(tok_embeddings[static_cast<uint64_t>(tid) * dim + i]);
    float* dst = streams + static_cast<uint64_t>(b) * num_streams * dim;
    for (uint32_t s = 0; s < num_streams; ++s) {
        dst[static_cast<uint64_t>(s) * dim + i] = v;
    }
}

// 18. Batched wide_residual_read + RMSNorm.
//     Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_wide_read_rmsnorm_batch(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t num_streams,
    uint32_t dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_factors[16];
    __shared__ float sh_warp[8];
    uint32_t tid = threadIdx.x;
    if (tid < num_streams) {
        sh_factors[tid] = sigmoidf_f32(read_logit[tid]);
    }
    __syncthreads();

    const float* sb = streams + static_cast<uint64_t>(b) * num_streams * dim;
    float* ob = out + static_cast<uint64_t>(b) * dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < num_streams; ++s) {
            acc += sh_factors[s] * sb[static_cast<uint64_t>(s) * dim + i];
        }
        ob[i] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if ((tid & 31u) == 0u) sh_warp[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_warp[w];
        sh_warp[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float scale = sh_warp[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        ob[i] = ob[i] * scale * norm_w[i];
    }
}

// 19. Batched in-place wide_residual_write (with optional `extra_update`).
//     Grid: (ceil(dim / 256), batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_wide_write_batch(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t batch,
    uint32_t num_streams,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (i >= dim || b >= batch) return;
    float u = update[static_cast<uint64_t>(b) * dim + i];
    if (extra_update != nullptr) {
        u += extra_update[static_cast<uint64_t>(b) * dim + i];
    }
    float* sb = streams + static_cast<uint64_t>(b) * num_streams * dim;
    for (uint32_t s = 0; s < num_streams; ++s) {
        float w = 2.0f * sigmoidf_f32(write_logit[s]);
        float r = 1.0f - max_forget * sigmoidf_f32(-retention_logit[s]);
        uint64_t off = static_cast<uint64_t>(s) * dim + i;
        sb[off] = sb[off] * r + u * w;
    }
}

// 20. Batched Wave32 BF16 matmul: shares each coalesced 16-byte `uint4` weight read across up to
//     16 tokens in registers (up to 16x DRAM reduction for chunked prefill and 2x-4x for MTP).
//     Grid: (ceil(rows / 4), ceil(batch / 16), 1), Block: (128, 1, 1).
extern "C" __global__ void nemochonk_matmul_bf16(
    const uint16_t* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t b0 = blockIdx.y * 16u;
    if (row >= rows || b0 >= batch) return;
    uint32_t nb = (batch - b0 < 16u) ? (batch - b0) : 16u;

    const uint16_t* row_ptr = weight + static_cast<uint64_t>(row) * cols;
    float acc[16];
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) acc[j] = 0.0f;

    if ((cols & 7u) == 0u && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u)) {
        const uint4* w4 = reinterpret_cast<const uint4*>(row_ptr);
        const float4* x_base = reinterpret_cast<const float4*>(x + static_cast<uint64_t>(b0) * cols);
        uint64_t stride4 = static_cast<uint64_t>(cols >> 2);
        uint32_t nvec = cols >> 3;

        #define LOAD_W8() \
            uint4 pack = w4[k]; \
            float w0 = bf16_to_f32(pack.x & 0xFFFFu); \
            float w1 = bf16_to_f32(pack.x >> 16); \
            float w2 = bf16_to_f32(pack.y & 0xFFFFu); \
            float w3 = bf16_to_f32(pack.y >> 16); \
            float w4v = bf16_to_f32(pack.z & 0xFFFFu); \
            float w5 = bf16_to_f32(pack.z >> 16); \
            float w6 = bf16_to_f32(pack.w & 0xFFFFu); \
            float w7 = bf16_to_f32(pack.w >> 16); \
            uint64_t k2 = static_cast<uint64_t>(k) * 2u

        #define DOT_J(idx) do { \
            float4 xa = x_base[static_cast<uint64_t>(idx) * stride4 + k2]; \
            float4 xb = x_base[static_cast<uint64_t>(idx) * stride4 + k2 + 1u]; \
            acc[idx] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w \
                      + w4v * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w; \
        } while (0)

        if (nb == 16u) {
            for (uint32_t k = lane; k < nvec; k += WARP) {
                LOAD_W8();
                #pragma unroll
                for (uint32_t j = 0; j < 16u; ++j) { DOT_J(j); }
            }
        } else if (nb == 8u) {
            for (uint32_t k = lane; k < nvec; k += WARP) {
                LOAD_W8();
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) { DOT_J(j); }
            }
        } else if (nb == 4u) {
            for (uint32_t k = lane; k < nvec; k += WARP) {
                LOAD_W8();
                DOT_J(0); DOT_J(1); DOT_J(2); DOT_J(3);
            }
        } else if (nb == 3u) {
            for (uint32_t k = lane; k < nvec; k += WARP) {
                LOAD_W8();
                DOT_J(0); DOT_J(1); DOT_J(2);
            }
        } else if (nb == 2u) {
            for (uint32_t k = lane; k < nvec; k += WARP) {
                LOAD_W8();
                DOT_J(0); DOT_J(1);
            }
        } else {
            for (uint32_t k = lane; k < nvec; k += WARP) {
                LOAD_W8();
                for (uint32_t j = 0; j < nb; ++j) { DOT_J(j); }
            }
        }
        #undef DOT_J
        #undef LOAD_W8
    } else {
        for (uint32_t k = lane; k < cols; k += WARP) {
            float wv = bf16_to_f32(row_ptr[k]);
            for (uint32_t j = 0; j < nb; ++j) {
                acc[j] += wv * x[static_cast<uint64_t>(b0 + j) * cols + k];
            }
        }
    }

    float inv_clamp = apply_clamped_relu2 ? (1.0f / clamp_scale) : 0.0f;
    for (uint32_t j = 0; j < nb; ++j) {
        float v = warp_sum(acc[j]);
        if (lane == 0u) {
            if (apply_clamped_relu2 != 0u) {
                v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
            }
            out[static_cast<uint64_t>(b0 + j) * rows + row] = v;
        }
    }
}

// 21. Batched standard LayerNorm: Grid (batch, 1, 1), Block (256, 1, 1).
extern "C" __global__ void nemochonk_layernorm_batch(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    const float* xb = x + static_cast<uint64_t>(b) * dim;
    float* ob = out + static_cast<uint64_t>(b) * dim;

    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) sum += xb[i];
    sum = warp_sum(sum);
    if (lane == 0u) sh_red[wave] = sum;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_red[w];
        sh_red[0] = total / static_cast<float>(dim);
    }
    __syncthreads();
    float mean = sh_red[0];

    float var = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float d = xb[i] - mean;
        var += d * d;
    }
    var = warp_sum(var);
    if (lane == 0u) sh_red[wave] = var;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_std = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        ob[i] = (xb[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

// 22. Batched NORMALIZED_SIGMOID + score-space bias router: Grid (batch, 1, 1), Block (256, 1, 1).
extern "C" __global__ void nemochonk_sigmoid_score_bias_route_batch(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t batch,
    uint32_t num_experts,
    uint32_t top_k,
    float routed_scale
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    const float* lb = router_logits + static_cast<uint64_t>(b) * num_experts;
    uint32_t* id_out = topk_ids + static_cast<uint64_t>(b) * top_k;
    float* w_out = topk_weights + static_cast<uint64_t>(b) * top_k;

    __shared__ float sh_scores[1024];
    __shared__ float sh_raw[1024];
    __shared__ float sh_bv[8];
    __shared__ uint32_t sh_bi[8];
    __shared__ float sh_picked_w[32];

    for (uint32_t e = tid; e < num_experts; e += blockDim.x) {
        float s = sigmoidf_f32(lb[e]);
        sh_raw[e] = s;
        sh_scores[e] = s + router_biases[e];
    }
    __syncthreads();

    for (uint32_t k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        uint32_t best_i = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < num_experts; e += blockDim.x) {
            float v = sh_scores[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        for (int off = WARP / 2; off > 0; off >>= 1) {
            float ov = __shfl_down(best_v, off, WARP);
            uint32_t oi = __shfl_down(best_i, off, WARP);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sh_bv[wave] = best_v;
            sh_bi[wave] = best_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t w = 0; w < 8u; ++w) {
                if (sh_bv[w] > bv || (sh_bv[w] == bv && sh_bi[w] < bi)) {
                    bv = sh_bv[w];
                    bi = sh_bi[w];
                }
            }
            id_out[k] = bi;
            sh_picked_w[k] = sh_raw[bi];
            sh_scores[bi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float denom = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) denom += sh_picked_w[k];
        float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) w_out[k] = sh_picked_w[k] * scale;
    }
}

// 23. Batched MoE MXFP4 GEMV across `(top_k, batch)`: Grid (ceil(rows/4), top_k, batch), Block 128.
extern "C" __global__ void nemochonk_moe_mxfp4_matvec_batch(
    const uint8_t* __restrict__ all_codes,
    const uint8_t* __restrict__ all_scales,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t top_k,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t slot = blockIdx.y;
    uint32_t b = blockIdx.z;
    if (row >= rows) return;

    uint64_t bslot = static_cast<uint64_t>(b) * top_k + slot;
    uint32_t eid = topk_ids[bslot];
    uint64_t code_row_bytes = cols >> 1;
    uint64_t scale_row_bytes = cols >> 5;
    const uint8_t* row_codes =
        all_codes + (static_cast<uint64_t>(eid) * rows + row) * code_row_bytes;
    const uint8_t* row_scales =
        all_scales + (static_cast<uint64_t>(eid) * rows + row) * scale_row_bytes;
    const float* x_ptr = x_is_per_slot
        ? (x + bslot * cols)
        : (x + static_cast<uint64_t>(b) * cols);

    uint32_t num_blocks = cols >> 5;
    float acc = 0.0f;
    const uint4* codes_v4 = reinterpret_cast<const uint4*>(row_codes);
    const float4* x_v4 = reinterpret_cast<const float4*>(x_ptr);
    for (uint32_t blk = lane; blk < num_blocks; blk += WARP) {
        float sc = e8m0_to_f32(row_scales[blk]);
        uint4 pack = codes_v4[blk];
        uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        float partial = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            uint32_t u = words[w];
            float4 xa = x_v4[blk * 8u + w * 2u];
            float4 xb = x_v4[blk * 8u + w * 2u + 1u];
            partial += e2m1_to_f32(u & 0xFu) * xa.x;
            partial += e2m1_to_f32((u >> 4) & 0xFu) * xa.y;
            partial += e2m1_to_f32((u >> 8) & 0xFu) * xa.z;
            partial += e2m1_to_f32((u >> 12) & 0xFu) * xa.w;
            partial += e2m1_to_f32((u >> 16) & 0xFu) * xb.x;
            partial += e2m1_to_f32((u >> 20) & 0xFu) * xb.y;
            partial += e2m1_to_f32((u >> 24) & 0xFu) * xb.z;
            partial += e2m1_to_f32((u >> 28) & 0xFu) * xb.w;
        }
        acc += partial * sc;
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        if (apply_clamped_relu2 != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[bslot * rows + row] = acc;
    }
}

// 24. Batched MoE BF16 GEMV across `(top_k, batch)`: Grid (ceil(rows/4), top_k, batch), Block 128.
extern "C" __global__ void nemochonk_moe_bf16_matvec_batch(
    const uint16_t* __restrict__ all_weights,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t top_k,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t slot = blockIdx.y;
    uint32_t b = blockIdx.z;
    if (row >= rows) return;

    uint64_t bslot = static_cast<uint64_t>(b) * top_k + slot;
    uint32_t eid = topk_ids[bslot];
    const uint16_t* row_ptr = all_weights + (static_cast<uint64_t>(eid) * rows + row) * cols;
    const float* x_ptr = x_is_per_slot
        ? (x + bslot * cols)
        : (x + static_cast<uint64_t>(b) * cols);

    float acc = 0.0f;
    for (uint32_t k = lane; k < cols; k += WARP) {
        acc += bf16_to_f32(row_ptr[k]) * x_ptr[k];
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        if (apply_clamped_relu2 != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[bslot * rows + row] = acc;
    }
}

// 25. Batched MoE weighted reduce + RMSNorm: Grid (batch, 1, 1), Block (256, 1, 1).
extern "C" __global__ void nemochonk_moe_reduce_rmsnorm_batch(
    const float* __restrict__ slot_outs,
    const float* __restrict__ topk_weights,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t top_k,
    uint32_t latent_dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_w[32];
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    const float* wb = topk_weights + static_cast<uint64_t>(b) * top_k;
    const float* sb = slot_outs + static_cast<uint64_t>(b) * top_k * latent_dim;
    float* ob = out + static_cast<uint64_t>(b) * latent_dim;

    if (tid < top_k) sh_w[tid] = wb[tid];
    __syncthreads();

    float ss = 0.0f;
    for (uint32_t i = tid; i < latent_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            acc += sh_w[k] * sb[static_cast<uint64_t>(k) * latent_dim + i];
        }
        ob[i] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if (lane == 0u) sh_red[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(latent_dim) + eps);
    }
    __syncthreads();
    float scale = sh_red[0];
    for (uint32_t i = tid; i < latent_dim; i += blockDim.x) {
        ob[i] = ob[i] * scale * norm_w[i];
    }
}

// 26. MTP input fusion: concat `[rmsnorm(emb[token_ids[b]], norm_e), rmsnorm(prev_h[b], norm_h)]`.
//     Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_mtp_fuse_norm(
    const uint16_t* __restrict__ tok_embeddings,
    const uint32_t* __restrict__ token_ids,
    const float* __restrict__ prev_h,
    const float* __restrict__ norm_e,
    const float* __restrict__ norm_h,
    float* __restrict__ concat_out,
    uint32_t batch,
    uint32_t dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t tok = token_ids[b];
    const uint16_t* emb_row = tok_embeddings + static_cast<uint64_t>(tok) * dim;
    const float* hb = prev_h + static_cast<uint64_t>(b) * dim;
    float* out_e = concat_out + static_cast<uint64_t>(b) * (2u * dim);
    float* out_h = out_e + dim;

    float ss_e = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = bf16_to_f32(emb_row[i]);
        out_e[i] = v;
        ss_e += v * v;
    }
    ss_e = warp_sum(ss_e);
    if (lane == 0u) sh_red[wave] = ss_e;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float sc_e = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out_e[i] = out_e[i] * sc_e * norm_e[i];
    }

    float ss_h = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = hb[i];
        ss_h += v * v;
    }
    ss_h = warp_sum(ss_h);
    if (lane == 0u) sh_red[wave] = ss_h;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float sc_h = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out_h[i] = hb[i] * sc_h * norm_h[i];
    }
}

// 27. Batched single-stream RMSNorm: Grid (batch, 1, 1), Block (256, 1, 1).
extern "C" __global__ void nemochonk_rmsnorm_batch(
    const float* __restrict__ x,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    const float* xb = x + static_cast<uint64_t>(b) * dim;
    float* ob = out + static_cast<uint64_t>(b) * dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = xb[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0u) sh_red[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float sc = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        ob[i] = xb[i] * sc * norm_w[i];
    }
}

// 28. Elementwise residual accumulate: `dst[i] += a[i] + (b ? b[i] : 0)`.
//     Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_add_inplace(
    float* __restrict__ dst,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    if (b != nullptr) v += b[i];
    dst[i] += v;
}

// 29. Batched argmax over `[batch, vocab_size]`: Grid (batch, 1, 1), Block (256, 1, 1).
extern "C" __global__ void nemochonk_argmax_batch(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_tokens,
    uint32_t batch,
    uint32_t vocab_size
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float sh_v[8];
    __shared__ uint32_t sh_i[8];
    const float* lb = logits + static_cast<uint64_t>(b) * vocab_size;

    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < vocab_size; i += blockDim.x) {
        float v = lb[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = WARP / 2; off > 0; off >>= 1) {
        float ov = __shfl_down(best_v, off, WARP);
        uint32_t oi = __shfl_down(best_i, off, WARP);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sh_v[wave] = best_v;
        sh_i[wave] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t w = 0; w < 8u; ++w) {
            if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {
                bv = sh_v[w];
                bi = sh_i[w];
            }
        }
        out_tokens[b] = bi;
    }
}

// ============================================================================
// Vision encoder (Pixtral 30-layer ViT + PatchMerger + Adapter) & Multimodal kernels
// ============================================================================

// 30. In-place 2D complex RoPE for Pixtral ViT Q and K.
//     `q`, `k`: `[n_tok, n_heads * head_dim]`, `cos_sin`: `[n_tok, head_dim / 2]` float2.
//     Grid: (n_tok, n_heads, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_vit_rope_2d(
    float* __restrict__ q,
    float* __restrict__ k,
    const float2* __restrict__ cos_sin,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t head_dim
) {
    uint32_t t = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (t >= n_tok || h >= n_heads) return;
    uint32_t half = head_dim >> 1;
    uint64_t base = (static_cast<uint64_t>(t) * n_heads + h) * head_dim;
    const float2* cs = cos_sin + static_cast<uint64_t>(t) * half;

    for (uint32_t pair = threadIdx.x; pair < half; pair += blockDim.x) {
        float2 f = cs[pair];
        float c = f.x;
        float s = f.y;
        float qr = q[base + 2u * pair];
        float qi = q[base + 2u * pair + 1u];
        q[base + 2u * pair] = qr * c - qi * s;
        q[base + 2u * pair + 1u] = qr * s + qi * c;

        float kr = k[base + 2u * pair];
        float ki = k[base + 2u * pair + 1u];
        k[base + 2u * pair] = kr * c - ki * s;
        k[base + 2u * pair + 1u] = kr * s + ki * c;
    }
}

// 31. Full bidirectional multi-head self-attention for Pixtral ViT (online streaming softmax,
//     zero O(N^2) scratch memory, supports `head_dim <= 256` and arbitrary `n_tok`).
//     Grid: (n_tok, n_heads, 1), Block: (256, 1, 1) (8 Wave32 waves per (query, head)).
extern "C" __global__ void nemochonk_vit_attn(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t head_dim
) {
    uint32_t tq = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (tq >= n_tok || h >= n_heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    constexpr uint32_t NWAVES = 8u;
    uint64_t dv = static_cast<uint64_t>(n_heads) * head_dim;
    float scale = rsqrtf(static_cast<float>(head_dim));

    __shared__ float sh_q[256];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][256];

    const float* qh = q + static_cast<uint64_t>(tq) * dv + static_cast<uint64_t>(h) * head_dim;
    for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
        sh_q[i] = qh[i];
    }
    __syncthreads();

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; // up to 8*32 = 256 head_dim

    for (uint32_t tk = wave; tk < n_tok; tk += NWAVES) {
        const float* kh = k + static_cast<uint64_t>(tk) * dv + static_cast<uint64_t>(h) * head_dim;
        const float* vh = v + static_cast<uint64_t>(tk) * dv + static_cast<uint64_t>(h) * head_dim;
        float dot = 0.0f;
        for (uint32_t i = lane; i < head_dim; i += WARP) {
            dot += sh_q[i] * kh[i];
        }
        dot = __shfl(warp_sum(dot), 0, WARP) * scale;
        float new_m = fmaxf(m_w, dot);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - new_m);
        float beta = expf(dot - new_m);
        l_w = l_w * alpha + beta;
        m_w = new_m;

        uint32_t slot = 0u;
        for (uint32_t i = lane; i < head_dim; i += WARP) {
            o_reg[slot] = o_reg[slot] * alpha + beta * vh[i];
            slot += 1u;
        }
    }

    if (lane == 0u) {
        sh_m[wave] = m_w;
        sh_l[wave] = l_w;
    }
    {
        uint32_t slot = 0u;
        for (uint32_t i = lane; i < head_dim; i += WARP) {
            sh_o[wave][i] = o_reg[slot];
            slot += 1u;
        }
    }
    __syncthreads();

    // Merge the 8 wave accumulators across `0..head_dim`.
    float global_m = -INFINITY;
    for (uint32_t w = 0; w < NWAVES; ++w) {
        if (sh_m[w] > global_m) global_m = sh_m[w];
    }
    float global_l = 0.0f;
    float w_scales[NWAVES];
    for (uint32_t w = 0; w < NWAVES; ++w) {
        float sc = (sh_m[w] == -INFINITY) ? 0.0f : expf(sh_m[w] - global_m);
        w_scales[w] = sc;
        global_l += sh_l[w] * sc;
    }
    float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
    float* oh = out + static_cast<uint64_t>(tq) * dv + static_cast<uint64_t>(h) * head_dim;
    for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t w = 0; w < NWAVES; ++w) {
            acc += sh_o[w][i] * w_scales[w];
        }
        oh[i] = acc * inv_l;
    }
}

// 32. SwiGLU elementwise gate*up: `out[i] = silu(gate[i]) * up[i]`.
extern "C" __global__ void nemochonk_vit_swiglu_mul(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = siluf_f32(gate[i]) * up[i];
}

// 33. In-place tanh-approximate GELU (`VisionLanguageAdapter`).
extern "C" __global__ void nemochonk_vit_gelu_tanh(
    float* __restrict__ x,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
}

// 34. Pixtral PatchMerger spatial unfold permutation: channel-outer, (dy, dx)-inner.
//     `src`: `[grid_h * grid_w, dv]`, `dst`: `[merged_h * merged_w, dv * merge * merge]`.
//     Grid: (merged_h * merged_w, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_vit_patch_merge(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t dv,
    uint32_t merge
) {
    uint32_t mw = grid_w / merge;
    uint32_t merged_idx = blockIdx.x;
    uint32_t by = merged_idx / mw;
    uint32_t bx = merged_idx % mw;
    uint32_t m2 = merge * merge;
    uint32_t merged_dim = dv * m2;
    float* out_row = dst + static_cast<uint64_t>(merged_idx) * merged_dim;

    for (uint32_t idx = threadIdx.x; idx < merged_dim; idx += blockDim.x) {
        uint32_t c = idx / m2;
        uint32_t sub = idx % m2;
        uint32_t dy = sub / merge;
        uint32_t dx = sub % merge;
        uint32_t tok_i = (by * merge + dy) * grid_w + (bx * merge + dx);
        out_row[idx] = src[static_cast<uint64_t>(tok_i) * dv + c];
    }
}

// 35. Mixed text + image embedding broadcast across `num_streams` wide-residual streams.
//     If `img_slot_ids[b] != 0xFFFFFFFFu`, reads `img_embeds[slot, i]`; else reads BF16
//     `tok_embeddings[token_ids[b], i]`. Optionally writes flat `[batch, dim]` to `flat_out`.
//     Grid: (ceil(dim / 256), batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_embed_mixed_batch(
    const uint16_t* __restrict__ tok_embeddings,
    const uint32_t* __restrict__ token_ids,
    const uint32_t* __restrict__ img_slot_ids,
    const float* __restrict__ img_embeds,
    float* __restrict__ streams,
    float* __restrict__ flat_out,
    uint32_t batch,
    uint32_t num_streams,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (i >= dim || b >= batch) return;
    uint32_t slot = img_slot_ids[b];
    float v = (slot != 0xFFFFFFFFu)
        ? img_embeds[static_cast<uint64_t>(slot) * dim + i]
        : bf16_to_f32(tok_embeddings[static_cast<uint64_t>(token_ids[b]) * dim + i]);
    float* dst = streams + static_cast<uint64_t>(b) * num_streams * dim;
    for (uint32_t s = 0; s < num_streams; ++s) {
        dst[static_cast<uint64_t>(s) * dim + i] = v;
    }
    if (flat_out != nullptr) {
        flat_out[static_cast<uint64_t>(b) * dim + i] = v;
    }
}

// 36. MTP input fusion from F32 flat embeddings (used during multimodal prefill).
//     Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_mtp_fuse_norm_f32(
    const float* __restrict__ flat_embeds,
    const float* __restrict__ prev_h,
    const float* __restrict__ norm_e,
    const float* __restrict__ norm_h,
    float* __restrict__ concat_out,
    uint32_t batch,
    uint32_t dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    const float* eb = flat_embeds + static_cast<uint64_t>(b) * dim;
    const float* hb = prev_h + static_cast<uint64_t>(b) * dim;
    float* out_e = concat_out + static_cast<uint64_t>(b) * (2u * dim);
    float* out_h = out_e + dim;

    float ss_e = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = eb[i];
        ss_e += v * v;
    }
    ss_e = warp_sum(ss_e);
    if (lane == 0u) sh_red[wave] = ss_e;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float sc_e = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out_e[i] = eb[i] * sc_e * norm_e[i];
    }

    float ss_h = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = hb[i];
        ss_h += v * v;
    }
    ss_h = warp_sum(ss_h);
    if (lane == 0u) sh_red[wave] = ss_h;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float sc_h = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out_h[i] = hb[i] * sc_h * norm_h[i];
    }
}

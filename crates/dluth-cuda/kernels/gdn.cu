// Gated DeltaNet: a depthwise causal convolution over the q/k/v channels, then a delta-rule
// recurrent state, then a gated normalization. The reference is `dluth_kernels::gdn`.

// The token `lag` steps before position b of a batch whose first token is at `pos`, channel
// c: from the batch itself if it is that recent, else from the ring of the preceding tokens
// (the token at position p is in slot p % slots); zero before the start of the sequence.
__device__ __forceinline__ float gdn_earlier(const float* current, const float* ring, unsigned int channels,
                                             unsigned int slots, unsigned long long pos, unsigned int b,
                                             unsigned int lag, unsigned int c) {
    if (b >= lag) return current[(size_t)(b - lag) * channels + c];
    unsigned long long at = pos + b;
    return at >= lag ? ring[((at - lag) % slots) * channels + c] : 0.0f;
}

// The causal convolution and SiLU for a batch of `batch` consecutive tokens, one thread per
// channel:
//     out[b][c] = silu(w[c][kernel - 1] * x[b][c]
//                      + sum over j < kernel - 1 of w[c][j] * x[t - (kernel - 1 - j)])
// The ring holds the tokens before the batch; this launch writes the batch's own tokens
// there at the end. Each thread finishes every read of its channel before it writes, so a
// token of this launch cannot disturb another token's read. `slots` is the same count
// whatever the batch, which is what lets one launch put the batch's tokens back.
// Attention's `sconv_fixed` writes only a batch of one in place and defers the rest to
// `ring_store`.
// CPU reference: gdn::conv_step, token after token.
extern "C" __global__ void gdn_conv_step(const float* x, float* ring, const float* weight, float* out,
                                         unsigned int channels, unsigned int kernel, unsigned long long pos,
                                         unsigned int batch, unsigned int slots, const unsigned long long* d_pos,
                                         unsigned int pos_offset) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    unsigned long long base_pos = d_pos ? (*d_pos + (unsigned long long)pos_offset) : pos;
    const float* w = weight + (size_t)c * kernel;
    for (unsigned int b = 0; b < batch; ++b) {
        float sum = w[kernel - 1] * x[(size_t)b * channels + c];
        for (unsigned int j = 0; j + 1 < kernel; ++j)
            sum += w[j] * gdn_earlier(x, ring, channels, slots, base_pos, b, kernel - 1 - j, c);
        float v = sum;
        out[(size_t)b * channels + c] = v / (1.0f + expf(-v));
    }
    for (unsigned int b = 0; b < batch; ++b)
        ring[((base_pos + b) % slots) * channels + c] = x[(size_t)b * channels + c];
}

// Same causal convolution and SiLU as `gdn_conv_step`, reading each token's `channels` inputs
// from a strided packed buffer (`x[b * x_stride + c]`) so a whole verify/prefill batch runs in one launch.
// Specializes `kernel == 4` to keep weights and the 3-element tap history in registers across the
// entire batch (1 DRAM read of `x` per element instead of 4) with bit-identical addition order.
extern "C" __global__ void gdn_conv_strided(const float* x, float* ring, const float* weight, float* out,
                                            unsigned int channels, unsigned int x_stride, unsigned int kernel,
                                            unsigned long long pos, unsigned int batch, unsigned int slots,
                                            const unsigned long long* d_pos) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    unsigned long long base_pos = d_pos ? *d_pos : pos;
    const float* w = weight + (size_t)c * kernel;
    if (kernel == 4u) {
        float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        float h0 = (base_pos >= 3ull) ? ring[((base_pos - 3ull) % slots) * channels + c] : 0.0f;
        float h1 = (base_pos >= 2ull) ? ring[((base_pos - 2ull) % slots) * channels + c] : 0.0f;
        float h2 = (base_pos >= 1ull) ? ring[((base_pos - 1ull) % slots) * channels + c] : 0.0f;
        for (unsigned int b = 0u; b < batch; ++b) {
            float cur = x[(size_t)b * x_stride + c];
            float sum = w3 * cur;
            sum += w0 * h0;
            sum += w1 * h1;
            sum += w2 * h2;
            out[(size_t)b * channels + c] = sum / (1.0f + expf(-sum));
            h0 = h1;
            h1 = h2;
            h2 = cur;
        }
        unsigned int start = batch > slots ? (batch - slots) : 0u;
        for (unsigned int b = start; b < batch; ++b)
            ring[((base_pos + b) % slots) * channels + c] = x[(size_t)b * x_stride + c];
        return;
    }
    for (unsigned int b = 0; b < batch; ++b) {
        float sum = w[kernel - 1u] * x[(size_t)b * x_stride + c];
        for (unsigned int j = 0; j + 1u < kernel; ++j) {
            unsigned int lag = kernel - 1u - j;
            float prev;
            if (b >= lag) {
                prev = x[(size_t)(b - lag) * x_stride + c];
            } else {
                unsigned long long at = base_pos + b;
                prev = at >= lag ? ring[((at - lag) % slots) * channels + c] : 0.0f;
            }
            sum += w[j] * prev;
        }
        out[(size_t)b * channels + c] = sum / (1.0f + expf(-sum));
    }
    unsigned int start = batch > slots ? (batch - slots) : 0u;
    for (unsigned int b = start; b < batch; ++b)
        ring[((base_pos + b) % slots) * channels + c] = x[(size_t)b * x_stride + c];
}

// Batch-tiled causal convolution + SiLU for wide `kernel == 4` prefill batches (`batch > 128`).
// Tiles the batch dimension in 128-token chunks across `blockIdx.y` so all SMs stay saturated
// while keeping `ring` read-only (race-free); followed by `gdn_conv_ring_store`.
// Grid: (channels.div_ceil(256), batch.div_ceil(128), 1), block: (256, 1, 1).
extern "C" __global__ void gdn_conv_strided_k4_wide(const float* x, const float* ring, const float* weight, float* out,
                                                    unsigned int channels, unsigned int x_stride,
                                                    unsigned long long pos, unsigned int batch, unsigned int slots) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    unsigned int b_start = blockIdx.y * 128u;
    if (b_start >= batch) return;
    unsigned int b_end = b_start + 128u;
    if (b_end > batch) b_end = batch;
    const float* w = weight + (size_t)c * 4u;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    auto tap = [&](unsigned int lag) -> float {
        if (b_start >= lag) return x[(size_t)(b_start - lag) * x_stride + c];
        unsigned long long at = pos + b_start;
        return (at >= lag) ? ring[((at - lag) % slots) * channels + c] : 0.0f;
    };
    float h0 = tap(3u);
    float h1 = tap(2u);
    float h2 = tap(1u);
    for (unsigned int b = b_start; b < b_end; ++b) {
        float cur = x[(size_t)b * x_stride + c];
        float sum = w3 * cur;
        sum += w0 * h0;
        sum += w1 * h1;
        sum += w2 * h2;
        out[(size_t)b * channels + c] = sum / (1.0f + expf(-sum));
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
}

// Writes the trailing `min(batch, slots)` tokens of a wide convolution batch into `ring`.
// Grid: (channels.div_ceil(256), 1, 1), block: (256, 1, 1).
extern "C" __global__ void gdn_conv_ring_store(const float* x, float* ring, unsigned int channels,
                                               unsigned int x_stride, unsigned long long pos, unsigned int batch,
                                               unsigned int slots) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    unsigned int start = batch > slots ? (batch - slots) : 0u;
    for (unsigned int b = start; b < batch; ++b) {
        ring[((pos + b) % slots) * channels + c] = x[(size_t)b * x_stride + c];
    }
}

// Splits a fused `[batch, conv_dim + value_dim + 2 * heads_v]` GDN input projection into its
// four contiguous `[batch, width]` buffers so prefill runs one `Bf16Tiles` launch instead of four.
extern "C" __global__ void gdn_split_in(const float* fused, float* qkv, float* z, float* b_out, float* a_out,
                                        unsigned int batch, unsigned int conv_dim, unsigned int value_dim,
                                        unsigned int heads_v) {
    unsigned int stride = conv_dim + value_dim + 2u * heads_v;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * stride;
    if (idx >= total) return;
    unsigned int t = (unsigned int)(idx / stride);
    unsigned int c = (unsigned int)(idx % stride);
    float val = fused[idx];
    if (c < conv_dim) {
        qkv[(size_t)t * conv_dim + c] = val;
    } else if (c < conv_dim + value_dim) {
        z[(size_t)t * value_dim + (c - conv_dim)] = val;
    } else if (c < conv_dim + value_dim + heads_v) {
        b_out[(size_t)t * heads_v + (c - conv_dim - value_dim)] = val;
    } else {
        a_out[(size_t)t * heads_v + (c - conv_dim - value_dim - heads_v)] = val;
    }
}

// Vectorized `float4` variant of `gdn_split_in` (zero integer division/modulo).
// Requires `conv_dim`, `value_dim`, and `heads_v` multiples of 4 and 16-byte aligned buffers.
// Grid: (((conv_dim + value_dim + 2 * heads_v) / 4).div_ceil(256), batch, 1), block: (256, 1, 1).
extern "C" __global__ void gdn_split_in_vec4(const float* fused, float* qkv, float* z, float* b_out, float* a_out,
                                             unsigned int batch, unsigned int conv_dim, unsigned int value_dim,
                                             unsigned int heads_v) {
    unsigned int t = blockIdx.y;
    if (t >= batch) return;
    unsigned int cv = conv_dim >> 2;
    unsigned int vv = value_dim >> 2;
    unsigned int hv = heads_v >> 2;
    unsigned int sv = cv + vv + 2u * hv;
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= sv) return;
    float4 val = reinterpret_cast<const float4*>(fused + (size_t)t * (sv << 2))[v];
    if (v < cv) {
        reinterpret_cast<float4*>(qkv + (size_t)t * conv_dim)[v] = val;
    } else if (v < cv + vv) {
        reinterpret_cast<float4*>(z + (size_t)t * value_dim)[v - cv] = val;
    } else if (v < cv + vv + hv) {
        reinterpret_cast<float4*>(b_out + (size_t)t * heads_v)[v - cv - vv] = val;
    } else {
        reinterpret_cast<float4*>(a_out + (size_t)t * heads_v)[v - cv - vv - hv] = val;
    }
}

// The gated root-mean-square normalization of one head's `v_dim` values, with the stored
// weight and the gate's sigmoid:
//     out = x / sqrt(mean(x^2) + eps) * weight * sigmoid(gate)
// One warp per `(position, value head)`, 4 warps per 128-thread CTA (zero shared memory and
// zero `__syncthreads()`). Keeps `x` in registers when `v_dim <= 128` (single DRAM read).
// Grid: ((batch * heads).div_ceil(4), 1, 1), block: (128, 1, 1).
// CPU reference: gdn::gated_norm.
extern "C" __global__ void gdn_gated_norm(const float* x, const float* gate, const float* weight, float* out,
                                          unsigned int heads, unsigned int v_dim, float eps, unsigned int batch) {
    unsigned int run = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    unsigned int total = batch * heads;
    if (run >= total) return;
    unsigned int lane = threadIdx.x & 31u;
    const float* v = x + (size_t)run * v_dim;
    const float* z = gate + (size_t)run * v_dim;
    float* o = out + (size_t)run * v_dim;

    if (v_dim <= 128u) {
        float xv[4];
        float squares = 0.0f;
#pragma unroll
        for (unsigned int k = 0u; k < 4u; ++k) {
            unsigned int i = lane + k * 32u;
            float val = (i < v_dim) ? v[i] : 0.0f;
            xv[k] = val;
            squares += val * val;
        }
        for (int off = 16; off > 0; off >>= 1) squares += __shfl_xor_sync(0xffffffffu, squares, off);
        float inv = 1.0f / sqrtf(squares / (float)v_dim + eps);
#pragma unroll
        for (unsigned int k = 0u; k < 4u; ++k) {
            unsigned int i = lane + k * 32u;
            if (i < v_dim) o[i] = xv[k] * inv * weight[i] / (1.0f + expf(-z[i]));
        }
        return;
    }

    float squares = 0.0f;
    for (unsigned int i = lane; i < v_dim; i += 32u) squares += v[i] * v[i];
    for (int off = 16; off > 0; off >>= 1) squares += __shfl_xor_sync(0xffffffffu, squares, off);
    float inv = 1.0f / sqrtf(squares / (float)v_dim + eps);
    for (unsigned int i = lane; i < v_dim; i += 32u) o[i] = v[i] * inv * weight[i] / (1.0f + expf(-z[i]));
}

// One value head's `k_dim x v_dim` state, stepped through the positions of a batch.
//
// The state is loaded once before the positions and stored once after them, and the block
// owns one value head: warp `w` owns rows [16w, 16w + 16) and lane `l` owns columns l,
// l + 32, l + 64, l + 96. It stays in registers for the whole launch, so a chunk of
// positions and a sequence of single-token launches see the same values. `k_dim` and `v_dim` are at most 128.
//
// For value head h, key head h / (heads_v / heads_k): q and k are L2-normalized (q also
// scaled by 1/sqrt(k_dim)), the state decays, the delta rule updates it, and the output is
// the state read along q. CPU reference: gdn::step, position after position.
#define GDN_WARPS 8
#define GDN_ROWS 16
#define GDN_COLS 4
#define GDN_KDIM_MAX (GDN_WARPS * GDN_ROWS)
#define GDN_VDIM_MAX (32 * GDN_COLS)

extern "C" __global__ void gdn_recurrent_step(const float* mixed, const float* a, const float* b,
                                              const float* a_log, const float* dt_bias, float* state, float* out,
                                              unsigned int heads_k, unsigned int heads_v, unsigned int k_dim,
                                              unsigned int v_dim, unsigned int conv_dim, unsigned int positions) {
    __shared__ float qn[GDN_KDIM_MAX];
    __shared__ float kn[GDN_KDIM_MAX];
    __shared__ float delta[GDN_VDIM_MAX];
    __shared__ float part[GDN_WARPS][GDN_VDIM_MAX];
    __shared__ float scratch[2][256];
    __shared__ float scalars[2];
    unsigned int h = blockIdx.x;
    unsigned int key_width = heads_k * k_dim;
    unsigned int value_dim = heads_v * v_dim;
    unsigned int key_head = h / (heads_v / heads_k);
    unsigned int warp = threadIdx.x / 32;
    unsigned int lane = threadIdx.x % 32;
    float* base = state + (size_t)h * k_dim * v_dim;

    float s[GDN_ROWS][GDN_COLS];
#pragma unroll
    for (int r = 0; r < GDN_ROWS; ++r) {
        unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) {
            unsigned int dv = lane + 32 * c;
            s[r][c] = (kk < k_dim && dv < v_dim) ? base[(size_t)kk * v_dim + dv] : 0.0f;
        }
    }

    for (unsigned int p = 0; p < positions; ++p) {
        const float* row = mixed + (size_t)p * conv_dim;
        // The norms of this head's q and k, over k_dim values.
        float q = threadIdx.x < k_dim ? row[key_head * k_dim + threadIdx.x] : 0.0f;
        float k = threadIdx.x < k_dim ? row[key_width + key_head * k_dim + threadIdx.x] : 0.0f;
        scratch[0][threadIdx.x] = q * q;
        scratch[1][threadIdx.x] = k * k;
        __syncthreads();
        if (threadIdx.x == 0) {
            float qs = 0.0f, ks = 0.0f;
            for (unsigned int t = 0; t < blockDim.x; ++t) {
                qs += scratch[0][t];
                ks += scratch[1][t];
            }
            float qscale = 1.0f / sqrtf(qs + 1e-6f) / sqrtf((float)k_dim);
            float kscale = 1.0f / sqrtf(ks + 1e-6f);
            scratch[0][0] = qscale;
            scratch[1][0] = kscale;
            float gate = a[(size_t)p * heads_v + h] + dt_bias[h];
            float softplus = gate > 20.0f ? gate : logf(1.0f + expf(gate));
            scalars[0] = expf(-expf(a_log[h]) * softplus);
            scalars[1] = 1.0f / (1.0f + expf(-b[(size_t)p * heads_v + h]));
        }
        __syncthreads();
        if (threadIdx.x < k_dim) {
            qn[threadIdx.x] = row[key_head * k_dim + threadIdx.x] * scratch[0][0];
            kn[threadIdx.x] = row[key_width + key_head * k_dim + threadIdx.x] * scratch[1][0];
        }
        float decay = scalars[0];
        float beta = scalars[1];
        __syncthreads();

        // Decay the state and project it onto k: the memory of this position.
        float memory[GDN_COLS];
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) memory[c] = 0.0f;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
            for (int c = 0; c < GDN_COLS; ++c) {
                unsigned int dv = lane + 32 * c;
                if (kk < k_dim && dv < v_dim) {
                    s[r][c] *= decay;
                    memory[c] += s[r][c] * kn[kk];
                }
            }
        }
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) part[warp][lane + 32 * c] = memory[c];
        __syncthreads();
        if (threadIdx.x < v_dim) {
            float total = 0.0f;
            for (unsigned int w = 0; w < GDN_WARPS; ++w) total += part[w][threadIdx.x];
            float v = row[2 * key_width + h * v_dim + threadIdx.x];
            delta[threadIdx.x] = (v - total) * beta;
        }
        __syncthreads();

        // The delta rule, then the read along q.
        float value[GDN_COLS];
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) value[c] = 0.0f;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
            float kv = kk < k_dim ? kn[kk] : 0.0f;
            float qv = kk < k_dim ? qn[kk] : 0.0f;
#pragma unroll
            for (int c = 0; c < GDN_COLS; ++c) {
                unsigned int dv = lane + 32 * c;
                if (kk < k_dim && dv < v_dim) {
                    s[r][c] += kv * delta[dv];
                    value[c] += s[r][c] * qv;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) part[warp][lane + 32 * c] = value[c];
        __syncthreads();
        if (threadIdx.x < v_dim) {
            float total = 0.0f;
            for (unsigned int w = 0; w < GDN_WARPS; ++w) total += part[w][threadIdx.x];
            out[(size_t)p * value_dim + h * v_dim + threadIdx.x] = total;
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < GDN_ROWS; ++r) {
        unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) {
            unsigned int dv = lane + 32 * c;
            if (kk < k_dim && dv < v_dim) base[(size_t)kk * v_dim + dv] = s[r][c];
        }
    }
}

// Fused delta-rule recurrent step + per-head gated RMS norm + optional intermediate state
// checkpoints for speculative verify (`positions <= 9`). Reads `a`, `b`, `z` with arbitrary
// per-token strides so callers can pass views directly into a fused input projection buffer
// with zero copies, and writes `ckpt0..ckpt7` straight from registers (halving state traffic).
extern "C" __global__ void gdn_recurrent_gated_norm(
    const float* mixed, const float* a, const float* b, const float* z, const float* a_log, const float* dt_bias,
    const float* norm_w, float* state, float* ckpt0, float* ckpt1, float* ckpt2, float* ckpt3, float* ckpt4,
    float* ckpt5, float* ckpt6, float* ckpt7, float* out, unsigned int heads_k, unsigned int heads_v,
    unsigned int k_dim, unsigned int v_dim, unsigned int conv_dim, unsigned int ab_stride, unsigned int z_stride,
    unsigned int positions, float eps) {
    __shared__ float qn[GDN_KDIM_MAX];
    __shared__ float kn[GDN_KDIM_MAX];
    __shared__ float delta[GDN_VDIM_MAX];
    __shared__ float part[GDN_WARPS][GDN_VDIM_MAX];
    __shared__ float scratch[2][256];
    __shared__ float scalars[2];
    unsigned int h = blockIdx.x;
    unsigned int key_width = heads_k * k_dim;
    unsigned int value_dim = heads_v * v_dim;
    unsigned int key_head = h / (heads_v / heads_k);
    unsigned int warp = threadIdx.x / 32;
    unsigned int lane = threadIdx.x % 32;
    size_t head_offset = (size_t)h * k_dim * v_dim;
    float* base = state + head_offset;
    float* ckpts[8] = {ckpt0, ckpt1, ckpt2, ckpt3, ckpt4, ckpt5, ckpt6, ckpt7};

    float s[GDN_ROWS][GDN_COLS];
#pragma unroll
    for (int r = 0; r < GDN_ROWS; ++r) {
        unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) {
            unsigned int dv = lane + 32 * c;
            s[r][c] = (kk < k_dim && dv < v_dim) ? base[(size_t)kk * v_dim + dv] : 0.0f;
        }
    }

    float a_scale = expf(a_log[h]);
    float bias = dt_bias[h];
    float inv_sqrt_k = 1.0f / sqrtf((float)k_dim);
    float nw = threadIdx.x < v_dim ? norm_w[threadIdx.x] : 0.0f;

    for (unsigned int p = 0; p < positions; ++p) {
        const float* row = mixed + (size_t)p * conv_dim;
        float q = threadIdx.x < k_dim ? row[key_head * k_dim + threadIdx.x] : 0.0f;
        float k = threadIdx.x < k_dim ? row[key_width + key_head * k_dim + threadIdx.x] : 0.0f;
        float q2 = q * q;
        float k2 = k * k;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_xor_sync(0xffffffffu, q2, off);
            k2 += __shfl_xor_sync(0xffffffffu, k2, off);
        }
        if (lane == 0u) {
            scratch[0][warp] = q2;
            scratch[1][warp] = k2;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float qs = scratch[0][0] + scratch[0][1] + scratch[0][2] + scratch[0][3];
            float ks = scratch[1][0] + scratch[1][1] + scratch[1][2] + scratch[1][3];
            scratch[0][0] = (1.0f / sqrtf(qs + 1e-6f)) * inv_sqrt_k;
            scratch[1][0] = 1.0f / sqrtf(ks + 1e-6f);
            float gate = a[(size_t)p * ab_stride + h] + bias;
            float softplus = gate > 20.0f ? gate : logf(1.0f + expf(gate));
            scalars[0] = expf(-a_scale * softplus);
            scalars[1] = 1.0f / (1.0f + expf(-b[(size_t)p * ab_stride + h]));
        }
        __syncthreads();
        if (threadIdx.x < k_dim) {
            qn[threadIdx.x] = q * scratch[0][0];
            kn[threadIdx.x] = k * scratch[1][0];
        }
        float decay = scalars[0];
        float beta = scalars[1];
        __syncthreads();

        float memory[GDN_COLS];
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) memory[c] = 0.0f;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
            for (int c = 0; c < GDN_COLS; ++c) {
                unsigned int dv = lane + 32 * c;
                if (kk < k_dim && dv < v_dim) {
                    s[r][c] *= decay;
                    memory[c] += s[r][c] * kn[kk];
                }
            }
        }
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) part[warp][lane + 32 * c] = memory[c];
        __syncthreads();
        if (threadIdx.x < v_dim) {
            float total = 0.0f;
#pragma unroll
            for (unsigned int w = 0; w < GDN_WARPS; ++w) total += part[w][threadIdx.x];
            float v = row[2 * key_width + h * v_dim + threadIdx.x];
            delta[threadIdx.x] = (v - total) * beta;
        }
        __syncthreads();

        float value[GDN_COLS];
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) value[c] = 0.0f;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
            float kv = kk < k_dim ? kn[kk] : 0.0f;
            float qv = kk < k_dim ? qn[kk] : 0.0f;
#pragma unroll
            for (int c = 0; c < GDN_COLS; ++c) {
                unsigned int dv = lane + 32 * c;
                if (kk < k_dim && dv < v_dim) {
                    s[r][c] += kv * delta[dv];
                    value[c] += s[r][c] * qv;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) part[warp][lane + 32 * c] = value[c];
        __syncthreads();

        // Fused per-head gated RMS norm (warp-reduced across v_dim <= 128).
        float head_val = 0.0f;
        if (threadIdx.x < v_dim) {
#pragma unroll
            for (unsigned int w = 0; w < GDN_WARPS; ++w) head_val += part[w][threadIdx.x];
        }
        float sq_w = head_val * head_val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq_w += __shfl_xor_sync(0xffffffffu, sq_w, off);
        if (lane == 0u) scratch[0][warp] = sq_w;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float sq = scratch[0][0] + scratch[0][1] + scratch[0][2] + scratch[0][3];
            scratch[0][0] = 1.0f / sqrtf(sq / (float)v_dim + eps);
        }
        __syncthreads();
        if (threadIdx.x < v_dim) {
            float zv = z[(size_t)p * z_stride + h * v_dim + threadIdx.x];
            out[(size_t)p * value_dim + h * v_dim + threadIdx.x] =
                head_val * scratch[0][0] * nw / (1.0f + expf(-zv));
        }

        // Write intermediate state checkpoint directly from registers for verify rollback.
        if (p + 1u < positions && p < 8u && ckpts[p] != nullptr) {
            float* cbase = ckpts[p] + head_offset;
#pragma unroll
            for (int r = 0; r < GDN_ROWS; ++r) {
                unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
                for (int c = 0; c < GDN_COLS; ++c) {
                    unsigned int dv = lane + 32 * c;
                    if (kk < k_dim && dv < v_dim) cbase[(size_t)kk * v_dim + dv] = s[r][c];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < GDN_ROWS; ++r) {
        unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) {
            unsigned int dv = lane + 32 * c;
            if (kk < k_dim && dv < v_dim) base[(size_t)kk * v_dim + dv] = s[r][c];
        }
    }
}

// Verify-only delta-rule step + per-head gated RMS norm (`positions <= MAX_CHUNK`).
// Reads `state` once into registers without modifying it (using 16-byte `float4` loads when
// `v_dim == 128` and `state` is 16-byte aligned), writes the gated-norm outputs, and records
// compact per-position `(decay, kn, delta)` updates (`~257 KB/layer` for 8 positions instead of
// 7 full `2.1 MB` state checkpoints). `gdn_recurrent_commit_replay` later advances `state` in
// place by the accepted token count `keep` with identical FP32 arithmetic.
extern "C" __global__ void gdn_recurrent_verify_replay(
    const float* mixed, const float* a, const float* b, const float* z, const float* a_log, const float* dt_bias,
    const float* norm_w, const float* state, float* out, float* replay_decay, float* replay_kn, float* replay_delta,
    unsigned int heads_k, unsigned int heads_v, unsigned int k_dim, unsigned int v_dim, unsigned int conv_dim,
    unsigned int ab_stride, unsigned int z_stride, unsigned int positions, float eps) {
    __shared__ float qn[GDN_KDIM_MAX];
    __shared__ float kn[GDN_KDIM_MAX];
    __shared__ float delta[GDN_VDIM_MAX];
    __shared__ float part[GDN_WARPS][GDN_VDIM_MAX];
    __shared__ float scratch[2][256];
    __shared__ float scalars[2];
    unsigned int h = blockIdx.x;
    unsigned int key_width = heads_k * k_dim;
    unsigned int value_dim = heads_v * v_dim;
    unsigned int key_head = h / (heads_v / heads_k);
    unsigned int warp = threadIdx.x / 32;
    unsigned int lane = threadIdx.x % 32;
    const float* base = state + (size_t)h * k_dim * v_dim;

    float s[GDN_ROWS][GDN_COLS];
    bool vec4 = (v_dim == 128u) && (((size_t)base & 15u) == 0u);
    if (vec4) {
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
            if (kk < k_dim) {
                float4 sv = *reinterpret_cast<const float4*>(base + (size_t)kk * 128u + lane * 4u);
                s[r][0] = sv.x;
                s[r][1] = sv.y;
                s[r][2] = sv.z;
                s[r][3] = sv.w;
            } else {
                s[r][0] = 0.0f;
                s[r][1] = 0.0f;
                s[r][2] = 0.0f;
                s[r][3] = 0.0f;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
            for (int c = 0; c < GDN_COLS; ++c) {
                unsigned int dv = lane + 32 * c;
                s[r][c] = (kk < k_dim && dv < v_dim) ? base[(size_t)kk * v_dim + dv] : 0.0f;
            }
        }
    }

    float a_scale = expf(a_log[h]);
    float bias = dt_bias[h];
    float inv_sqrt_k = 1.0f / sqrtf((float)k_dim);
    float nw = threadIdx.x < v_dim ? norm_w[threadIdx.x] : 0.0f;

    for (unsigned int p = 0; p < positions; ++p) {
        const float* row = mixed + (size_t)p * conv_dim;
        float q = threadIdx.x < k_dim ? row[key_head * k_dim + threadIdx.x] : 0.0f;
        float k = threadIdx.x < k_dim ? row[key_width + key_head * k_dim + threadIdx.x] : 0.0f;
        float q2 = q * q;
        float k2 = k * k;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q2 += __shfl_xor_sync(0xffffffffu, q2, off);
            k2 += __shfl_xor_sync(0xffffffffu, k2, off);
        }
        if (lane == 0u) {
            scratch[0][warp] = q2;
            scratch[1][warp] = k2;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float qs = scratch[0][0] + scratch[0][1] + scratch[0][2] + scratch[0][3];
            float ks = scratch[1][0] + scratch[1][1] + scratch[1][2] + scratch[1][3];
            scratch[0][0] = (1.0f / sqrtf(qs + 1e-6f)) * inv_sqrt_k;
            scratch[1][0] = 1.0f / sqrtf(ks + 1e-6f);
            float gate = a[(size_t)p * ab_stride + h] + bias;
            float softplus = gate > 20.0f ? gate : logf(1.0f + expf(gate));
            scalars[0] = expf(-a_scale * softplus);
            scalars[1] = 1.0f / (1.0f + expf(-b[(size_t)p * ab_stride + h]));
            replay_decay[(size_t)p * heads_v + h] = scalars[0];
        }
        __syncthreads();
        if (threadIdx.x < k_dim) {
            float qnv = q * scratch[0][0];
            float knv = k * scratch[1][0];
            qn[threadIdx.x] = qnv;
            kn[threadIdx.x] = knv;
            replay_kn[((size_t)p * heads_v + h) * k_dim + threadIdx.x] = knv;
        }
        float decay = scalars[0];
        float beta = scalars[1];
        __syncthreads();

        float memory[GDN_COLS];
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) memory[c] = 0.0f;
        if (vec4) {
#pragma unroll
            for (int r = 0; r < GDN_ROWS; ++r) {
                unsigned int kk = warp * GDN_ROWS + r;
                if (kk < k_dim) {
                    float kv = kn[kk];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s[r][c] *= decay;
                        memory[c] += s[r][c] * kv;
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) part[warp][lane * 4u + c] = memory[c];
        } else {
#pragma unroll
            for (int r = 0; r < GDN_ROWS; ++r) {
                unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
                for (int c = 0; c < GDN_COLS; ++c) {
                    unsigned int dv = lane + 32 * c;
                    if (kk < k_dim && dv < v_dim) {
                        s[r][c] *= decay;
                        memory[c] += s[r][c] * kn[kk];
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < GDN_COLS; ++c) part[warp][lane + 32 * c] = memory[c];
        }
        __syncthreads();
        if (threadIdx.x < v_dim) {
            float total = 0.0f;
#pragma unroll
            for (unsigned int w = 0; w < GDN_WARPS; ++w) total += part[w][threadIdx.x];
            float v = row[2 * key_width + h * v_dim + threadIdx.x];
            float dv_val = (v - total) * beta;
            delta[threadIdx.x] = dv_val;
            replay_delta[((size_t)p * heads_v + h) * v_dim + threadIdx.x] = dv_val;
        }
        __syncthreads();

        float value[GDN_COLS];
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) value[c] = 0.0f;
        if (vec4) {
            float4 d4 = *reinterpret_cast<const float4*>(delta + lane * 4u);
            float d0 = d4.x, d1 = d4.y, d2 = d4.z, d3 = d4.w;
#pragma unroll
            for (int r = 0; r < GDN_ROWS; ++r) {
                unsigned int kk = warp * GDN_ROWS + r;
                if (kk < k_dim) {
                    float kv = kn[kk];
                    float qv = qn[kk];
                    s[r][0] += kv * d0;
                    value[0] += s[r][0] * qv;
                    s[r][1] += kv * d1;
                    value[1] += s[r][1] * qv;
                    s[r][2] += kv * d2;
                    value[2] += s[r][2] * qv;
                    s[r][3] += kv * d3;
                    value[3] += s[r][3] * qv;
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) part[warp][lane * 4u + c] = value[c];
        } else {
#pragma unroll
            for (int r = 0; r < GDN_ROWS; ++r) {
                unsigned int kk = warp * GDN_ROWS + r;
                float kv = kk < k_dim ? kn[kk] : 0.0f;
                float qv = kk < k_dim ? qn[kk] : 0.0f;
#pragma unroll
                for (int c = 0; c < GDN_COLS; ++c) {
                    unsigned int dv = lane + 32 * c;
                    if (kk < k_dim && dv < v_dim) {
                        s[r][c] += kv * delta[dv];
                        value[c] += s[r][c] * qv;
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < GDN_COLS; ++c) part[warp][lane + 32 * c] = value[c];
        }
        __syncthreads();

        float head_val = 0.0f;
        if (threadIdx.x < v_dim) {
#pragma unroll
            for (unsigned int w = 0; w < GDN_WARPS; ++w) head_val += part[w][threadIdx.x];
        }
        float sq_w = head_val * head_val;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq_w += __shfl_xor_sync(0xffffffffu, sq_w, off);
        if (lane == 0u) scratch[0][warp] = sq_w;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float sq = scratch[0][0] + scratch[0][1] + scratch[0][2] + scratch[0][3];
            scratch[0][0] = 1.0f / sqrtf(sq / (float)v_dim + eps);
        }
        __syncthreads();
        if (threadIdx.x < v_dim) {
            float zv = z[(size_t)p * z_stride + h * v_dim + threadIdx.x];
            out[(size_t)p * value_dim + h * v_dim + threadIdx.x] =
                head_val * scratch[0][0] * nw / (1.0f + expf(-zv));
        }
        __syncthreads();
    }
}

// Advances `state` in place by `keep` accepted verify steps using the compact `(decay, kn, delta)`
// records saved by `gdn_recurrent_verify_replay`. Every `(h, k, v)` state entry is independent so
// this runs fully coalesced across all SMs with zero barriers. `__fmul_rn` prevents fusing `s * dec`
// with `+ kv * d`, matching the separate decay and delta-update steps in `gdn_recurrent_gated_norm`
// bit-for-bit.
extern "C" __global__ void gdn_recurrent_commit_replay(
    float* state, const float* replay_decay, const float* replay_kn, const float* replay_delta,
    unsigned int heads_v, unsigned int k_dim, unsigned int v_dim, unsigned int keep, unsigned int vec4) {
    if (vec4) {
        unsigned int v4_dim = v_dim >> 2;
        size_t total4 = (size_t)heads_v * k_dim * v4_dim;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total4) return;
        unsigned int v4 = (unsigned int)(idx % v4_dim);
        size_t hk = idx / v4_dim;
        unsigned int k = (unsigned int)(hk % k_dim);
        unsigned int h = (unsigned int)(hk / k_dim);
        float4 s = reinterpret_cast<const float4*>(state)[idx];
        for (unsigned int p = 0; p < keep; ++p) {
            float dec = replay_decay[(size_t)p * heads_v + h];
            float kv = replay_kn[((size_t)p * heads_v + h) * k_dim + k];
            float4 d = reinterpret_cast<const float4*>(replay_delta + ((size_t)p * heads_v + h) * v_dim)[v4];
            s.x = __fmul_rn(s.x, dec) + kv * d.x;
            s.y = __fmul_rn(s.y, dec) + kv * d.y;
            s.z = __fmul_rn(s.z, dec) + kv * d.z;
            s.w = __fmul_rn(s.w, dec) + kv * d.w;
        }
        reinterpret_cast<float4*>(state)[idx] = s;
    } else {
        size_t total = (size_t)heads_v * k_dim * v_dim;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        unsigned int v = (unsigned int)(idx % v_dim);
        size_t hk = idx / v_dim;
        unsigned int k = (unsigned int)(hk % k_dim);
        unsigned int h = (unsigned int)(hk / k_dim);
        float s = state[idx];
        for (unsigned int p = 0; p < keep; ++p) {
            float dec = replay_decay[(size_t)p * heads_v + h];
            float kv = replay_kn[((size_t)p * heads_v + h) * k_dim + k];
            float d = replay_delta[((size_t)p * heads_v + h) * v_dim + v];
            s = __fmul_rn(s, dec) + kv * d;
        }
        state[idx] = s;
    }
}

// Multi-slot causal convolution and SiLU across `batch` independent sequence slots in one
// launch (`blockIdx.y` = slot index). Reads `x[b * x_stride + c]`, reads and updates slot
// `b`'s conv ring `ring_ptrs[b]` at `d_pos[b]`, and writes `out[b * channels + c]`.
// Matches `gdn_conv_step` bit-for-bit in addition order.
extern "C" __global__ void gdn_conv_slots(const float* x, const unsigned long long* ring_ptrs, const float* weight,
                                          float* out, unsigned int channels, unsigned int x_stride, unsigned int kernel,
                                          unsigned int slots, const unsigned long long* d_pos, unsigned int batch) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int b = blockIdx.y;
    if (c >= channels || b >= batch) return;
    float* ring = reinterpret_cast<float*>(ring_ptrs[b]);
    unsigned long long pos = d_pos[b];
    const float* w = weight + (size_t)c * kernel;
    float cur = x[(size_t)b * x_stride + c];
    float sum = w[kernel - 1] * cur;
    for (unsigned int j = 0; j + 1 < kernel; ++j) {
        unsigned int lag = kernel - 1 - j;
        float prev = (pos >= (unsigned long long)lag) ? ring[((pos - (unsigned long long)lag) % slots) * channels + c]
                                                      : 0.0f;
        sum += w[j] * prev;
    }
    out[(size_t)b * channels + c] = sum / (1.0f + expf(-sum));
    ring[(pos % slots) * channels + c] = cur;
}

// Multi-slot fused delta-rule step + per-head gated RMS norm across `batch` independent
// sequence slots in one launch (`blockIdx.x` = value head, `blockIdx.y` = slot index).
// Uses coalesced 16-byte `float4` state loads/stores when `v_dim == 128` and aligned, with
// bit-identical addition order to `gdn_recurrent_gated_norm`.
extern "C" __global__ void gdn_recurrent_gated_norm_slots(
    const float* mixed, const float* a, const float* b, const float* z, const float* a_log, const float* dt_bias,
    const float* norm_w, const unsigned long long* state_ptrs, float* out, unsigned int heads_k, unsigned int heads_v,
    unsigned int k_dim, unsigned int v_dim, unsigned int conv_dim, unsigned int ab_stride, unsigned int z_stride,
    unsigned int batch, float eps) {
    __shared__ float qn[GDN_KDIM_MAX];
    __shared__ float kn[GDN_KDIM_MAX];
    __shared__ float delta[GDN_VDIM_MAX];
    __shared__ float part[GDN_WARPS][GDN_VDIM_MAX];
    __shared__ float scratch[2][256];
    __shared__ float scalars[2];
    unsigned int h = blockIdx.x;
    unsigned int slot = blockIdx.y;
    if (slot >= batch) return;
    unsigned int key_width = heads_k * k_dim;
    unsigned int value_dim = heads_v * v_dim;
    unsigned int key_head = h / (heads_v / heads_k);
    unsigned int warp = threadIdx.x / 32;
    unsigned int lane = threadIdx.x % 32;
    size_t head_offset = (size_t)h * k_dim * v_dim;
    float* base = reinterpret_cast<float*>(state_ptrs[slot]) + head_offset;

    float s[GDN_ROWS][GDN_COLS];
    bool vec4 = (v_dim == 128u) && (((size_t)base & 15u) == 0u);
    if (vec4) {
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
            if (kk < k_dim) {
                float4 sv = *reinterpret_cast<const float4*>(base + (size_t)kk * 128u + lane * 4u);
                s[r][0] = sv.x;
                s[r][1] = sv.y;
                s[r][2] = sv.z;
                s[r][3] = sv.w;
            } else {
                s[r][0] = 0.0f;
                s[r][1] = 0.0f;
                s[r][2] = 0.0f;
                s[r][3] = 0.0f;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
            for (int c = 0; c < GDN_COLS; ++c) {
                unsigned int dv = lane + 32 * c;
                s[r][c] = (kk < k_dim && dv < v_dim) ? base[(size_t)kk * v_dim + dv] : 0.0f;
            }
        }
    }

    float a_scale = expf(a_log[h]);
    float bias = dt_bias[h];
    float inv_sqrt_k = 1.0f / sqrtf((float)k_dim);
    float nw = threadIdx.x < v_dim ? norm_w[threadIdx.x] : 0.0f;

    const float* row = mixed + (size_t)slot * conv_dim;
    float q = threadIdx.x < k_dim ? row[key_head * k_dim + threadIdx.x] : 0.0f;
    float k = threadIdx.x < k_dim ? row[key_width + key_head * k_dim + threadIdx.x] : 0.0f;
    float q2 = q * q;
    float k2 = k * k;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q2 += __shfl_xor_sync(0xffffffffu, q2, off);
        k2 += __shfl_xor_sync(0xffffffffu, k2, off);
    }
    if (lane == 0u) {
        scratch[0][warp] = q2;
        scratch[1][warp] = k2;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float qs = scratch[0][0] + scratch[0][1] + scratch[0][2] + scratch[0][3];
        float ks = scratch[1][0] + scratch[1][1] + scratch[1][2] + scratch[1][3];
        scratch[0][0] = (1.0f / sqrtf(qs + 1e-6f)) * inv_sqrt_k;
        scratch[1][0] = 1.0f / sqrtf(ks + 1e-6f);
        float gate = a[(size_t)slot * ab_stride + h] + bias;
        float softplus = gate > 20.0f ? gate : logf(1.0f + expf(gate));
        scalars[0] = expf(-a_scale * softplus);
        scalars[1] = 1.0f / (1.0f + expf(-b[(size_t)slot * ab_stride + h]));
    }
    __syncthreads();
    if (threadIdx.x < k_dim) {
        qn[threadIdx.x] = q * scratch[0][0];
        kn[threadIdx.x] = k * scratch[1][0];
    }
    float decay = scalars[0];
    float beta = scalars[1];
    __syncthreads();

    float memory[GDN_COLS];
#pragma unroll
    for (int c = 0; c < GDN_COLS; ++c) memory[c] = 0.0f;
    if (vec4) {
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
            if (kk < k_dim) {
                float kv = kn[kk];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s[r][c] *= decay;
                    memory[c] += s[r][c] * kv;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) part[warp][lane * 4u + c] = memory[c];
    } else {
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
            for (int c = 0; c < GDN_COLS; ++c) {
                unsigned int dv = lane + 32 * c;
                if (kk < k_dim && dv < v_dim) {
                    s[r][c] *= decay;
                    memory[c] += s[r][c] * kn[kk];
                }
            }
        }
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) part[warp][lane + 32 * c] = memory[c];
    }
    __syncthreads();
    if (threadIdx.x < v_dim) {
        float total = 0.0f;
#pragma unroll
        for (unsigned int w = 0; w < GDN_WARPS; ++w) total += part[w][threadIdx.x];
        float v = row[2 * key_width + h * v_dim + threadIdx.x];
        delta[threadIdx.x] = (v - total) * beta;
    }
    __syncthreads();

    float value[GDN_COLS];
#pragma unroll
    for (int c = 0; c < GDN_COLS; ++c) value[c] = 0.0f;
    if (vec4) {
        float4 d4 = *reinterpret_cast<const float4*>(delta + lane * 4u);
        float d0 = d4.x, d1 = d4.y, d2 = d4.z, d3 = d4.w;
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
            if (kk < k_dim) {
                float kv = kn[kk];
                float qv = qn[kk];
                s[r][0] += kv * d0;
                value[0] += s[r][0] * qv;
                s[r][1] += kv * d1;
                value[1] += s[r][1] * qv;
                s[r][2] += kv * d2;
                value[2] += s[r][2] * qv;
                s[r][3] += kv * d3;
                value[3] += s[r][3] * qv;
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) part[warp][lane * 4u + c] = value[c];
    } else {
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
            float kv = kk < k_dim ? kn[kk] : 0.0f;
            float qv = kk < k_dim ? qn[kk] : 0.0f;
#pragma unroll
            for (int c = 0; c < GDN_COLS; ++c) {
                unsigned int dv = lane + 32 * c;
                if (kk < k_dim && dv < v_dim) {
                    s[r][c] += kv * delta[dv];
                    value[c] += s[r][c] * qv;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < GDN_COLS; ++c) part[warp][lane + 32 * c] = value[c];
    }
    __syncthreads();

    float head_val = 0.0f;
    if (threadIdx.x < v_dim) {
#pragma unroll
        for (unsigned int w = 0; w < GDN_WARPS; ++w) head_val += part[w][threadIdx.x];
    }
    float sq_w = head_val * head_val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq_w += __shfl_xor_sync(0xffffffffu, sq_w, off);
    if (lane == 0u) scratch[0][warp] = sq_w;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float sq = scratch[0][0] + scratch[0][1] + scratch[0][2] + scratch[0][3];
        scratch[0][0] = 1.0f / sqrtf(sq / (float)v_dim + eps);
    }
    __syncthreads();
    if (threadIdx.x < v_dim) {
        float zv = z[(size_t)slot * z_stride + h * v_dim + threadIdx.x];
        out[(size_t)slot * value_dim + h * v_dim + threadIdx.x] =
            head_val * scratch[0][0] * nw / (1.0f + expf(-zv));
    }

    if (vec4) {
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
            if (kk < k_dim) {
                float4 sv = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
                *reinterpret_cast<float4*>(base + (size_t)kk * 128u + lane * 4u) = sv;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < GDN_ROWS; ++r) {
            unsigned int kk = warp * GDN_ROWS + r;
#pragma unroll
            for (int c = 0; c < GDN_COLS; ++c) {
                unsigned int dv = lane + 32 * c;
                if (kk < k_dim && dv < v_dim) base[(size_t)kk * v_dim + dv] = s[r][c];
            }
        }
    }
}

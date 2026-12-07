// Four-stream hyper-connections: the residual stream is `hc` copies of the hidden state,
// mixed through a low-rank bottleneck. Each kernel is one step of
// `dluth_kernels::hyperconn`, which stays the reference.

// The token embedding copied into every stream, for each of `batch` positions:
//     out[b][g][i] = embedding[b][i]
extern "C" __global__ void hc_init_streams(const float* embedding, float* out, unsigned int hc,
                                           unsigned int hidden, unsigned int batch) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * hc * hidden;
    if (index >= total) return;
    out[index] = embedding[index / ((unsigned long long)hc * hidden) * hidden + index % hidden];
}

// The root-mean-square over each stream's `hidden` values, scaled by `1 + weight`:
//     out[b][g][i] = x[b][g][i] / sqrt(mean(x[b][g]^2) + eps) * (1 + w[g][i])
// One block per (position, stream).
// CPU reference: hyperconn::grouped_rmsnorm_one_plus_w, once per stream.
extern "C" __global__ void hc_group_norm(const float* x, const float* w, float* out, unsigned int hc,
                                         unsigned int hidden, float eps, unsigned int batch) {
    __shared__ float part[256];
    unsigned int g = blockIdx.x % hc;
    unsigned int b = blockIdx.x / hc;
    if (b >= batch) return;
    const float* v = x + ((size_t)b * hc + g) * hidden;
    const float* wg = w + (size_t)g * hidden;
    float* o = out + ((size_t)b * hc + g) * hidden;
    float squares = 0.0f;
    for (unsigned int i = threadIdx.x; i < hidden; i += blockDim.x) squares += v[i] * v[i];
    part[threadIdx.x] = squares;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (unsigned int t = 1; t < blockDim.x; ++t) squares += part[t];
        part[0] = 1.0f / sqrtf(squares / (float)hidden + eps);
    }
    __syncthreads();
    float scale = part[0];
    for (unsigned int i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = v[i] * scale * (1.0f + wg[i]);
}

// One row of a matrix product for every position, `act` choosing the activation applied to
// the row's sum: 0 keeps it, 1 gives `silu(sum * scale)`, 2 gives `sigmoid(sum)`:
//     out[b][r] = act(sum over c of w[r * cols + c] * x[b * cols + c])
// One block per (position, row). CPU reference: hyperconn::matvec, then silu or sigmoid.
extern "C" __global__ void hc_matvec(const float* w, const float* x, float* out, unsigned int rows,
                                     unsigned int cols, float scale, unsigned int act, unsigned int batch) {
    __shared__ float part[256];
    unsigned int row = blockIdx.x;
    unsigned int b = blockIdx.y;
    if (row >= rows || b >= batch) return;
    const float* wr = w + (size_t)row * cols;
    const float* xv = x + (size_t)b * cols;
    float sum = 0.0f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) sum += wr[c] * xv[c];
    part[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (unsigned int t = 1; t < blockDim.x; ++t) sum += part[t];
        if (act == 1) {
            float v = sum * scale;
            sum = v / (1.0f + expf(-v));
        } else if (act == 2) {
            sum = 1.0f / (1.0f + expf(-sum));
        }
        out[(size_t)b * rows + row] = sum;
    }
}

// The average of the streams, each weighted per element:
//     out[b][i] = (1 / hc) * sum over g of weights[b][g * hidden + i] * normed[b][g * hidden + i]
extern "C" __global__ void hc_mean(const float* weights, const float* normed, float* out, unsigned int hc,
                                   unsigned int hidden, unsigned int batch) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * hidden;
    if (index >= total) return;
    unsigned long long b = index / hidden;
    unsigned int i = (unsigned int)(index % hidden);
    const float* all = normed + b * hc * hidden;
    const float* w = weights + b * hc * hidden;
    float sum = 0.0f;
    for (unsigned int g = 0; g < hc; ++g) sum += w[(size_t)g * hidden + i] * all[(size_t)g * hidden + i];
    out[index] = sum / (float)hc;
}

// A sublayer output written back into every stream:
//     out[b][g][i] = hyper[b][g][i] + y[b][i] * 2 * sigmoid(logits[b * hc + g] / hc)
// CPU reference: hyperconn::inject.
extern "C" __global__ void hc_inject(const float* hyper, const float* y, const float* logits, float* out,
                                     unsigned int hc, unsigned int hidden, unsigned int batch) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * hc * hidden;
    if (index >= total) return;
    unsigned long long b = index / ((unsigned long long)hc * hidden);
    unsigned int i = (unsigned int)(index % hidden);
    unsigned int g = (unsigned int)(index / hidden % hc);
    float weight = 2.0f / (1.0f + expf(-logits[b * hc + g] / (float)hc));
    out[index] = hyper[index] + y[b * hidden + i] * weight;
}

__device__ __forceinline__ float hc_apply_act(float sum, float scale, unsigned int act) {
    if (act == 1) {
        float v = sum * scale;
        return v / (1.0f + expf(-v));
    }
    if (act == 2) return 1.0f / (1.0f + expf(-sum));
    return sum;
}

// Fast matrix product for narrow matrices (cols <= 256, e.g. up projection [hc*hidden, lowrank]).
// One block of 256 threads computes 256 rows across up to 8 tokens, staging the tokens' inputs in
// shared memory so each weight row is read once per 8 tokens.
// Grid: (rows.div_ceil(256), batch.div_ceil(8), 1), block: (256, 1, 1).
extern "C" __global__ void hc_matvec_narrow(const float* w, const float* x, float* out, unsigned int rows,
                                            unsigned int cols, float scale, unsigned int act, unsigned int batch) {
    __shared__ float xs[8][256];
    unsigned int b0 = blockIdx.y * 8;
    unsigned int nb = batch - b0;
    if (nb > 8) nb = 8;
    unsigned int total_in = nb * cols;
    for (unsigned int idx = threadIdx.x; idx < total_in; idx += blockDim.x) {
        unsigned int v = idx / cols;
        unsigned int c = idx % cols;
        xs[v][c] = x[(size_t)(b0 + v) * cols + c];
    }
    __syncthreads();
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float* wr = w + (size_t)row * cols;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int c = 0; c < cols; ++c) {
        float wv = wr[c];
        for (unsigned int v = 0; v < nb; ++v) acc[v] += wv * xs[v][c];
    }
    for (unsigned int v = 0; v < nb; ++v) out[(size_t)(b0 + v) * rows + row] = hc_apply_act(acc[v], scale, act);
}

// Fast matrix product for wide matrices (cols > 256, e.g. down [lowrank, hc*hidden] and block
// [hc, hc*hidden]). One block of 256 threads computes one row across up to 8 tokens, reading each
// weight row once with vectorized float4 loads when aligned and reducing with warp shuffles.
// Grid: (rows, batch.div_ceil(8), 1), block: (256, 1, 1).
extern "C" __global__ void hc_matvec_wide(const float* w, const float* x, float* out, unsigned int rows,
                                          unsigned int cols, float scale, unsigned int act, unsigned int batch,
                                          unsigned int wide) {
    __shared__ float part[8][8];
    unsigned int row = blockIdx.x;
    unsigned int b0 = blockIdx.y * 8;
    if (row >= rows || b0 >= batch) return;
    unsigned int nb = batch - b0;
    if (nb > 8) nb = 8;
    const float* wr = w + (size_t)row * cols;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (wide) {
        for (unsigned int c = threadIdx.x * 4; c < cols; c += blockDim.x * 4) {
            float4 wv = *reinterpret_cast<const float4*>(wr + c);
            for (unsigned int v = 0; v < nb; ++v) {
                float4 xv = *reinterpret_cast<const float4*>(x + (size_t)(b0 + v) * cols + c);
                acc[v] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    } else {
        for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
            float wv = wr[c];
            for (unsigned int v = 0; v < nb; ++v) acc[v] += wv * x[(size_t)(b0 + v) * cols + c];
        }
    }
    for (unsigned int v = 0; v < nb; ++v) {
        for (int o = 16; o > 0; o >>= 1) acc[v] += __shfl_xor_sync(0xffffffffu, acc[v], o);
    }
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp = threadIdx.x >> 5;
    if (lane == 0) {
        for (unsigned int v = 0; v < nb; ++v) part[warp][v] = acc[v];
    }
    __syncthreads();
    if (threadIdx.x < nb) {
        unsigned int v = threadIdx.x;
        float sum = 0.0f;
        for (unsigned int ww = 0; ww < 8; ++ww) sum += part[ww][v];
        out[(size_t)(b0 + v) * rows + row] = hc_apply_act(sum, scale, act);
    }
}

// Applies `hc_apply_act(x[i], scale, act)` in place (used after BF16 Matmat/Bf16Tiles projections).
extern "C" __global__ void hc_act_inplace(float* x, float scale, unsigned int act, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = hc_apply_act(x[i], scale, act);
}

// Broadcast-adds projected token embeddings `[batch, hidden]` into projected streams
// `[batch, hc, hidden]`: `out[t, g, i] = h_proj[t, g, i] + e_proj[t, i]`.
extern "C" __global__ void mtp_add_embed(
    const float* h_proj,
    const float* e_proj,
    float* out,
    unsigned int hc,
    unsigned int hidden,
    unsigned int batch
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)batch * hc * hidden;
    if (idx >= total) return;
    unsigned int t = (unsigned int)(idx / ((unsigned long long)hc * hidden));
    unsigned int i = (unsigned int)(idx % hidden);
    out[idx] = h_proj[idx] + e_proj[(unsigned long long)t * hidden + i];
}

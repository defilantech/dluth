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

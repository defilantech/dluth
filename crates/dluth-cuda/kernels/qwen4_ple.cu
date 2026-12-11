// Per-layer n-gram embedding, the two steps no other kernel covers: the gate over the
// hyper-connection streams and the dilated causal convolution. Each mirrors the matching
// function of `dluth_kernels::ple`, whose CPU reference is the oracle.
//
// Both are decode-shaped: one token per launch. The forward pass they serve advances one
// position at a time (`Qwen4::feed`, crates/dluth-model/src/qwen4/model.rs), so a batch form
// would be dead code until that pass grows a batched path.

// The gate of one or more tokens (`blockIdx.y` = token index), for every stream:
//     dot[g]       = key[g] . query[g] / sqrt(hidden)
//     magnitude[g] = sqrt(max(|dot[g]|, 1e-6))
//     weight[g]    = sigmoid(sign(dot[g]) * magnitude[g])
//     gated[g][i]  = weight[g] * value[i]
// One block of 256 threads per (stream, token); the dot is reduced through shared memory.
// CPU reference: ple::features.
extern "C" __global__ void ple_gate(const float* key, const float* query, const float* value,
                                    float* gated, unsigned int hc, unsigned int hidden) {
    __shared__ float part[256];
    unsigned int g = blockIdx.x;
    unsigned int b = blockIdx.y;
    if (g >= hc) return;
    const float* k = key + ((size_t)b * hc + g) * hidden;
    const float* q = query + ((size_t)b * hc + g) * hidden;
    const float* v = value + (size_t)b * hidden;
    float dot = 0.0f;
    for (unsigned int i = threadIdx.x; i < hidden; i += blockDim.x) dot += k[i] * q[i];
    part[threadIdx.x] = dot;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (unsigned int t = 1; t < blockDim.x; ++t) dot += part[t];
        dot /= sqrtf((float)hidden);
        float magnitude = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        float signed_gate = dot > 0.0f ? magnitude : (dot < 0.0f ? -magnitude : 0.0f);
        part[0] = 1.0f / (1.0f + expf(-signed_gate));
    }
    __syncthreads();
    float weight = part[0];
    float* o = gated + ((size_t)b * hc + g) * hidden;
    for (unsigned int i = threadIdx.x; i < hidden; i += blockDim.x) o[i] = weight * v[i];
}

// The causal convolution over one token with its dilation, and SiLU, one thread per channel:
//     out[c] = silu(w[c][kernel - 1] * x[c]
//                   + sum over j < kernel - 1 of w[c][j] * state[c][j * dilation])
// `state` is `[channels, (kernel - 1) * dilation]`, oldest first. This launch writes the
// token into its own channel's history after every read of that channel, so no other
// thread's read can be disturbed. CPU reference: ple::conv_step.
extern "C" __global__ void ple_conv_step(const float* x, float* state, const float* weight, float* out,
                                         unsigned int channels, unsigned int kernel, unsigned int dilation) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    unsigned int taps = (kernel - 1) * dilation;
    const float* w = weight + (size_t)c * kernel;
    float* s = state + (size_t)c * taps;
    float sum = w[kernel - 1] * x[c];
    for (unsigned int j = 0; j + 1 < kernel; ++j) sum += w[j] * s[j * dilation];
    float v = sum;
    out[c] = v / (1.0f + expf(-v));
    for (unsigned int t = 0; t + 1 < taps; ++t) s[t] = s[t + 1];
    if (taps > 0) s[taps - 1] = x[c];
}

// Batched version of `ple_conv_step` over `batch` consecutive tokens, one thread per channel.
// For the Qwen4 shape (`kernel == 4`, `dilation == 3`, `taps == 9`), keeps the 4 weights and 9
// tap-history floats in registers across the entire sweep and writes `state` once at the end,
// eliminating per-token global state reads/shifts with bit-identical addition order.
extern "C" __global__ void ple_conv_batch(const float* x, float* state, const float* weight, float* out,
                                          unsigned int channels, unsigned int kernel, unsigned int dilation,
                                          unsigned int batch) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    unsigned int taps = (kernel - 1) * dilation;
    const float* w = weight + (size_t)c * kernel;
    float* s = state + (size_t)c * taps;
    if (kernel == 4u && dilation == 3u) {
        float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        float r0 = s[0], r1 = s[1], r2 = s[2], r3 = s[3], r4 = s[4], r5 = s[5], r6 = s[6], r7 = s[7], r8 = s[8];
        for (unsigned int b = 0; b < batch; ++b) {
            float xb = x[(size_t)b * channels + c];
            float sum = w3 * xb;
            sum += w0 * r0;
            sum += w1 * r3;
            sum += w2 * r6;
            out[(size_t)b * channels + c] = sum / (1.0f + expf(-sum));
            r0 = r1;
            r1 = r2;
            r2 = r3;
            r3 = r4;
            r4 = r5;
            r5 = r6;
            r6 = r7;
            r7 = r8;
            r8 = xb;
        }
        s[0] = r0;
        s[1] = r1;
        s[2] = r2;
        s[3] = r3;
        s[4] = r4;
        s[5] = r5;
        s[6] = r6;
        s[7] = r7;
        s[8] = r8;
        return;
    }
    for (unsigned int b = 0; b < batch; ++b) {
        float xb = x[(size_t)b * channels + c];
        float sum = w[kernel - 1] * xb;
        for (unsigned int j = 0; j + 1 < kernel; ++j) sum += w[j] * s[j * dilation];
        out[(size_t)b * channels + c] = sum / (1.0f + expf(-sum));
        for (unsigned int t = 0; t + 1 < taps; ++t) s[t] = s[t + 1];
        if (taps > 0) s[taps - 1] = xb;
    }
}

// Multi-slot version of `ple_conv_step`: one launch advances `batch` independent sequence
// slots (`blockIdx.y` = slot index), each updating its own conv state pointer `state_ptrs[b]`
// with bit-identical addition order to `ple_conv_step`.
extern "C" __global__ void ple_conv_slots(const float* x, const unsigned long long* state_ptrs, const float* weight,
                                          float* out, unsigned int channels, unsigned int kernel, unsigned int dilation,
                                          unsigned int batch) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int b = blockIdx.y;
    if (c >= channels || b >= batch) return;
    unsigned int taps = (kernel - 1) * dilation;
    const float* w = weight + (size_t)c * kernel;
    float* s = reinterpret_cast<float*>(state_ptrs[b]) + (size_t)c * taps;
    float xb = x[(size_t)b * channels + c];
    float sum = w[kernel - 1] * xb;
    for (unsigned int j = 0; j + 1 < kernel; ++j) sum += w[j] * s[j * dilation];
    out[(size_t)b * channels + c] = sum / (1.0f + expf(-sum));
    for (unsigned int t = 0; t + 1 < taps; ++t) s[t] = s[t + 1];
    if (taps > 0) s[taps - 1] = xb;
}

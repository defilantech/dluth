// The BF16 mixture-of-experts step: the selected experts' gate/up rows, SiLU, their down
// rows, and the shared expert. The weights are read in the stored BF16 form, exactly as
// `dluth_kernels::moe` reads them, and every sum is f32.
//
// Routing is not here: the token's expert list and weights come from the router, and each
// kernel is told which token and expert every entry of its list belongs to.

// `out[i] = 0` for `n` floats, before the routed experts' contributions are added up.
extern "C" __global__ void moe_zero(float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 0.0f;
}

// For every entry `m` of the list, the gate and up rows of its expert, activated into one
// value per intermediate index:
//     gated[m][i] = silu(w[e][i] . x[t]) * (w[e][intermediate + i] . x[t])
// One block per (row tile, list entry); `segs` threads share a row and add their partial
// sums by shuffles. Each launch reads only the slices of the experts its list names: the
// stride of one expert's slice is `2 * intermediate * cols` BF16 values, `4 * intermediate *
// cols` bytes.
// CPU reference: moe::step's gate_up matvec and cpu::silu_mul, once per expert.
extern "C" __global__ void moe_gate_up_swiglu(const unsigned short* w, const float* x, const unsigned int* token,
                                              const unsigned int* expert, float* gated, unsigned int intermediate,
                                              unsigned int cols, unsigned int members, unsigned long long stride,
                                              unsigned int segs) {
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    unsigned int m = blockIdx.y;
    unsigned int begin = (unsigned int)((unsigned long long)seg * cols / segs);
    unsigned int end = (unsigned int)((unsigned long long)(seg + 1) * cols / segs);
    float gate = 0.0f, up = 0.0f;
    if (row < intermediate) {
        const float* xv = x + (size_t)token[m] * cols;
        const unsigned short* wg = w + (size_t)expert[m] * stride + (size_t)row * cols;
        const unsigned short* wu = wg + (size_t)intermediate * cols;
        for (unsigned int c = begin; c < end; ++c) {
            float value = xv[c];
            gate += __uint_as_float((unsigned int)wg[c] << 16) * value;
            up += __uint_as_float((unsigned int)wu[c] << 16) * value;
        }
    }
    // Every thread of the warp takes part in the shuffles, including those past the last row.
    for (unsigned int offset = segs / 2; offset > 0; offset /= 2) {
        gate += __shfl_xor_sync(0xffffffffu, gate, offset);
        up += __shfl_xor_sync(0xffffffffu, up, offset);
    }
    if (seg == 0 && row < intermediate) gated[(size_t)m * intermediate + row] = gate / (1.0f + expf(-gate)) * up;
}

// The selected experts' down rows for one token, weighted and added up in the list's order:
//     out[r] = sum over j of weight[j] * (w[expert[j]][r] . gated[j])
// One block per (row tile, position); every block reads the list's entries itself, so a
// launch holds one position's experts and the sum stays inside the block.
// CPU reference: moe::step's down matvec and weighted sum.
extern "C" __global__ void moe_down_sum(const unsigned short* w, const float* gated, const unsigned int* expert,
                                        const float* weight, float* out, unsigned int rows, unsigned int cols,
                                        unsigned int k, unsigned long long stride, unsigned int segs) {
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    unsigned int begin = (unsigned int)((unsigned long long)seg * cols / segs);
    unsigned int end = (unsigned int)((unsigned long long)(seg + 1) * cols / segs);
    float total = 0.0f;
    for (unsigned int j = 0; j < k; ++j) {
        float dot = 0.0f;
        if (row < rows) {
            const unsigned short* wr = w + (size_t)expert[j] * stride + (size_t)row * cols;
            const float* gv = gated + (size_t)j * cols;
            for (unsigned int c = begin; c < end; ++c) dot += __uint_as_float((unsigned int)wr[c] << 16) * gv[c];
        }
        for (unsigned int offset = segs / 2; offset > 0; offset /= 2)
            dot += __shfl_xor_sync(0xffffffffu, dot, offset);
        total += weight[j] * dot;
    }
    if (seg == 0 && row < rows) out[row] = total;
}

// One list entry's down rows, weighted and added into its token's output:
//     out[token[m]][r] += weight[m] * (w[expert[m]][r] . gated[m])
// One block per (row tile, list entry). A grouped launch holds each token at most once, so
// no two blocks write the same float; a token's other lists are other launches.
extern "C" __global__ void moe_down_add(const unsigned short* w, const float* gated, const unsigned int* token,
                                        const unsigned int* expert, const float* weight, float* out,
                                        unsigned int rows, unsigned int cols, unsigned int members,
                                        unsigned long long stride, unsigned int segs) {
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    unsigned int m = blockIdx.y;
    unsigned int begin = (unsigned int)((unsigned long long)seg * cols / segs);
    unsigned int end = (unsigned int)((unsigned long long)(seg + 1) * cols / segs);
    float dot = 0.0f;
    if (row < rows) {
        const unsigned short* wr = w + (size_t)expert[m] * stride + (size_t)row * cols;
        const float* gv = gated + (size_t)m * cols;
        for (unsigned int c = begin; c < end; ++c) dot += __uint_as_float((unsigned int)wr[c] << 16) * gv[c];
    }
    for (unsigned int offset = segs / 2; offset > 0; offset /= 2) dot += __shfl_xor_sync(0xffffffffu, dot, offset);
    if (seg == 0 && row < rows) out[(size_t)token[m] * rows + row] += weight[m] * dot;
}

// The shared expert's gated activation: out[i] = silu(gate[i]) * up[i].
// CPU reference: cpu::silu_mul.
extern "C" __global__ void moe_silu_mul(const float* gate, const float* up, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    out[i] = g / (1.0f + expf(-g)) * up[i];
}

// One BF16 matrix times a run of tokens, one row per block:
//     out[t][r] = sum over c of w[r * cols + c] * x[t * cols + c]
// The shared expert's four projections use it; `segs` threads share a row and add their
// partial sums by shuffles, as the routed kernels do.
extern "C" __global__ void moe_matvec(const unsigned short* w, const float* x, float* out, unsigned int rows,
                                      unsigned int cols, unsigned int tokens, unsigned int segs) {
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    unsigned int t = blockIdx.y;
    float sum = 0.0f;
    if (row < rows) {
        const unsigned short* wr = w + (size_t)row * cols;
        const float* xv = x + (size_t)t * cols;
        if ((cols & 7u) == 0u && (((size_t)wr | (size_t)xv) & 15u) == 0u) {
            for (unsigned int c = seg * 8; c < cols; c += segs * 8) {
                uint4 bits = *reinterpret_cast<const uint4*>(wr + c);
                const float4* xb = reinterpret_cast<const float4*>(xv + c);
                float4 lo = xb[0], hi = xb[1];
                sum += __uint_as_float(bits.x << 16) * lo.x + __uint_as_float(bits.x & 0xffff0000u) * lo.y
                     + __uint_as_float(bits.y << 16) * lo.z + __uint_as_float(bits.y & 0xffff0000u) * lo.w
                     + __uint_as_float(bits.z << 16) * hi.x + __uint_as_float(bits.z & 0xffff0000u) * hi.y
                     + __uint_as_float(bits.w << 16) * hi.z + __uint_as_float(bits.w & 0xffff0000u) * hi.w;
            }
        } else {
            unsigned int begin = (unsigned int)((unsigned long long)seg * cols / segs);
            unsigned int end = (unsigned int)((unsigned long long)(seg + 1) * cols / segs);
            for (unsigned int c = begin; c < end; ++c) sum += __uint_as_float((unsigned int)wr[c] << 16) * xv[c];
        }
    }
    for (unsigned int offset = segs / 2; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    if (seg == 0 && row < rows) out[(size_t)t * rows + row] = sum;
}

// The shared expert added with its sigmoid gate:
//     out[t][r] += sigmoid(scale[t]) * down[t][r]
extern "C" __global__ void moe_scale_add(const float* scale, const float* down, float* out, unsigned int hidden,
                                         unsigned int tokens) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (unsigned long long)hidden * tokens) return;
    unsigned long long t = index / hidden;
    out[index] += (1.0f / (1.0f + expf(-scale[t]))) * down[index];
}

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

// Fused shared expert gate + up + SiLU + expert gate sigmoid for `batch` tokens (`1..=8`):
//   row < si:  out_gated[t * si + row] = silu(w_gate[row] . x[t]) * (w_up[row] . x[t])
//   row == si: out_scale[t]            = sigmoid(w_expert_gate[0] . x[t])
// Replaces 4 separate launches (gate, up, expert_gate, silu_mul) with 1 launch, and for
template <int NB>
__device__ __forceinline__ void moe_shared_gate_up_silu_nb(
    const unsigned short* w_gate, const unsigned short* w_up, const unsigned short* w_egate, const float* x,
    float* out_gated, float* out_scale, unsigned int si, unsigned int cols, unsigned int batch, unsigned int segs,
    unsigned long long row, unsigned int seg) {
    float g[NB];
    float u[NB];
#pragma unroll
    for (int t = 0; t < NB; ++t) {
        g[t] = 0.0f;
        u[t] = 0.0f;
    }
    if (row < si) {
        const unsigned short* wg = w_gate + (size_t)row * cols;
        const unsigned short* wu = w_up + (size_t)row * cols;
        if ((cols & 7u) == 0u && (((size_t)wg | (size_t)wu | (size_t)x) & 15u) == 0u) {
            for (unsigned int c = seg * 8; c < cols; c += segs * 8) {
                uint4 bg = *reinterpret_cast<const uint4*>(wg + c);
                uint4 bu = *reinterpret_cast<const uint4*>(wu + c);
                float g0 = __uint_as_float(bg.x << 16), g1 = __uint_as_float(bg.x & 0xffff0000u);
                float g2 = __uint_as_float(bg.y << 16), g3 = __uint_as_float(bg.y & 0xffff0000u);
                float g4 = __uint_as_float(bg.z << 16), g5 = __uint_as_float(bg.z & 0xffff0000u);
                float g6 = __uint_as_float(bg.w << 16), g7 = __uint_as_float(bg.w & 0xffff0000u);
                float u0 = __uint_as_float(bu.x << 16), u1 = __uint_as_float(bu.x & 0xffff0000u);
                float u2 = __uint_as_float(bu.y << 16), u3 = __uint_as_float(bu.y & 0xffff0000u);
                float u4 = __uint_as_float(bu.z << 16), u5 = __uint_as_float(bu.z & 0xffff0000u);
                float u6 = __uint_as_float(bu.w << 16), u7 = __uint_as_float(bu.w & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < NB; ++t) {
                    if (t < (int)batch) {
                        const float4* xb = reinterpret_cast<const float4*>(x + (size_t)t * cols + c);
                        float4 lo = xb[0], hi = xb[1];
                        g[t] += g0 * lo.x + g1 * lo.y + g2 * lo.z + g3 * lo.w + g4 * hi.x + g5 * hi.y + g6 * hi.z
                              + g7 * hi.w;
                        u[t] += u0 * lo.x + u1 * lo.y + u2 * lo.z + u3 * lo.w + u4 * hi.x + u5 * hi.y + u6 * hi.z
                              + u7 * hi.w;
                    }
                }
            }
        } else {
            unsigned int begin = (unsigned int)((unsigned long long)seg * cols / segs);
            unsigned int end = (unsigned int)((unsigned long long)(seg + 1) * cols / segs);
            for (unsigned int c = begin; c < end; ++c) {
                float gv = __uint_as_float((unsigned int)wg[c] << 16);
                float uv = __uint_as_float((unsigned int)wu[c] << 16);
#pragma unroll
                for (int t = 0; t < NB; ++t) {
                    if (t < (int)batch) {
                        float xv = x[(size_t)t * cols + c];
                        g[t] += gv * xv;
                        u[t] += uv * xv;
                    }
                }
            }
        }
    } else if (row == si) {
        if ((cols & 7u) == 0u && (((size_t)w_egate | (size_t)x) & 15u) == 0u) {
            for (unsigned int c = seg * 8; c < cols; c += segs * 8) {
                uint4 bg = *reinterpret_cast<const uint4*>(w_egate + c);
                float g0 = __uint_as_float(bg.x << 16), g1 = __uint_as_float(bg.x & 0xffff0000u);
                float g2 = __uint_as_float(bg.y << 16), g3 = __uint_as_float(bg.y & 0xffff0000u);
                float g4 = __uint_as_float(bg.z << 16), g5 = __uint_as_float(bg.z & 0xffff0000u);
                float g6 = __uint_as_float(bg.w << 16), g7 = __uint_as_float(bg.w & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < NB; ++t) {
                    if (t < (int)batch) {
                        const float4* xb = reinterpret_cast<const float4*>(x + (size_t)t * cols + c);
                        float4 lo = xb[0], hi = xb[1];
                        g[t] += g0 * lo.x + g1 * lo.y + g2 * lo.z + g3 * lo.w + g4 * hi.x + g5 * hi.y + g6 * hi.z
                              + g7 * hi.w;
                    }
                }
            }
        } else {
            unsigned int begin = (unsigned int)((unsigned long long)seg * cols / segs);
            unsigned int end = (unsigned int)((unsigned long long)(seg + 1) * cols / segs);
            for (unsigned int c = begin; c < end; ++c) {
                float gv = __uint_as_float((unsigned int)w_egate[c] << 16);
#pragma unroll
                for (int t = 0; t < NB; ++t) {
                    if (t < (int)batch) g[t] += gv * x[(size_t)t * cols + c];
                }
            }
        }
    }
    for (unsigned int offset = segs / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int t = 0; t < NB; ++t) {
            if (t < (int)batch) {
                g[t] += __shfl_xor_sync(0xffffffffu, g[t], offset);
                u[t] += __shfl_xor_sync(0xffffffffu, u[t], offset);
            }
        }
    }
    if (seg == 0) {
        if (row < si) {
#pragma unroll
            for (int t = 0; t < NB; ++t) {
                if (t < (int)batch) out_gated[(size_t)t * si + row] = (g[t] / (1.0f + expf(-g[t]))) * u[t];
            }
        } else if (row == si) {
#pragma unroll
            for (int t = 0; t < NB; ++t) {
                if (t < (int)batch) out_scale[t] = 1.0f / (1.0f + expf(-g[t]));
            }
        }
    }
}

// batch > 1 loads each BF16 weight once across all tokens in the verify batch.
// Templated on NB so accumulators stay in registers (0-byte stack frame).
extern "C" __global__ void moe_shared_gate_up_silu(const unsigned short* w_gate, const unsigned short* w_up,
                                                   const unsigned short* w_egate, const float* x, float* out_gated,
                                                   float* out_scale, unsigned int si, unsigned int cols,
                                                   unsigned int batch, unsigned int segs) {
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    switch (batch) {
        case 1u:
            moe_shared_gate_up_silu_nb<1>(w_gate, w_up, w_egate, x, out_gated, out_scale, si, cols, 1u, segs, row, seg);
            break;
        case 2u:
            moe_shared_gate_up_silu_nb<2>(w_gate, w_up, w_egate, x, out_gated, out_scale, si, cols, 2u, segs, row, seg);
            break;
        case 4u:
            moe_shared_gate_up_silu_nb<4>(w_gate, w_up, w_egate, x, out_gated, out_scale, si, cols, 4u, segs, row, seg);
            break;
        case 8u:
            moe_shared_gate_up_silu_nb<8>(w_gate, w_up, w_egate, x, out_gated, out_scale, si, cols, 8u, segs, row, seg);
            break;
        default:
            moe_shared_gate_up_silu_nb<8>(w_gate, w_up, w_egate, x, out_gated, out_scale, si, cols, batch, segs, row,
                                          seg);
            break;
    }
}

template <int NB>
__device__ __forceinline__ void moe_shared_down_add_nb(const unsigned short* w_down, const float* gated,
                                                       const float* scale, float* out, unsigned int rows,
                                                       unsigned int cols, unsigned int batch, unsigned int segs,
                                                       unsigned long long row, unsigned int seg) {
    float sum[NB];
#pragma unroll
    for (int t = 0; t < NB; ++t) sum[t] = 0.0f;
    if (row < rows) {
        const unsigned short* wr = w_down + (size_t)row * cols;
        if ((cols & 7u) == 0u && (((size_t)wr | (size_t)gated) & 15u) == 0u) {
            for (unsigned int c = seg * 8; c < cols; c += segs * 8) {
                uint4 bits = *reinterpret_cast<const uint4*>(wr + c);
                float w0 = __uint_as_float(bits.x << 16), w1 = __uint_as_float(bits.x & 0xffff0000u);
                float w2 = __uint_as_float(bits.y << 16), w3 = __uint_as_float(bits.y & 0xffff0000u);
                float w4 = __uint_as_float(bits.z << 16), w5 = __uint_as_float(bits.z & 0xffff0000u);
                float w6 = __uint_as_float(bits.w << 16), w7 = __uint_as_float(bits.w & 0xffff0000u);
#pragma unroll
                for (int t = 0; t < NB; ++t) {
                    if (t < (int)batch) {
                        const float4* xb = reinterpret_cast<const float4*>(gated + (size_t)t * cols + c);
                        float4 lo = xb[0], hi = xb[1];
                        sum[t] += w0 * lo.x + w1 * lo.y + w2 * lo.z + w3 * lo.w + w4 * hi.x + w5 * hi.y + w6 * hi.z
                                + w7 * hi.w;
                    }
                }
            }
        } else {
            unsigned int begin = (unsigned int)((unsigned long long)seg * cols / segs);
            unsigned int end = (unsigned int)((unsigned long long)(seg + 1) * cols / segs);
            for (unsigned int c = begin; c < end; ++c) {
                float wv = __uint_as_float((unsigned int)wr[c] << 16);
#pragma unroll
                for (int t = 0; t < NB; ++t) {
                    if (t < (int)batch) sum[t] += wv * gated[(size_t)t * cols + c];
                }
            }
        }
    }
    for (unsigned int offset = segs / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int t = 0; t < NB; ++t) {
            if (t < (int)batch) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], offset);
        }
    }
    if (seg == 0 && row < rows) {
#pragma unroll
        for (int t = 0; t < NB; ++t) {
            if (t < (int)batch) out[(size_t)t * rows + row] += scale[t] * sum[t];
        }
    }
}

// Fused shared expert down projection + gated residual add for `batch` tokens (`1..=8`):
//   out[t * rows + row] += scale[t] * (w_down[row] . gated[t])
// Replaces 2 separate launches (down matvec + scale_add) with 1 launch, keeping accumulators in
// registers (0-byte stack frame).
extern "C" __global__ void moe_shared_down_add(const unsigned short* w_down, const float* gated, const float* scale,
                                               float* out, unsigned int rows, unsigned int cols, unsigned int batch,
                                               unsigned int segs) {
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    switch (batch) {
        case 1u:
            moe_shared_down_add_nb<1>(w_down, gated, scale, out, rows, cols, 1u, segs, row, seg);
            break;
        case 2u:
            moe_shared_down_add_nb<2>(w_down, gated, scale, out, rows, cols, 2u, segs, row, seg);
            break;
        case 4u:
            moe_shared_down_add_nb<4>(w_down, gated, scale, out, rows, cols, 4u, segs, row, seg);
            break;
        case 8u:
            moe_shared_down_add_nb<8>(w_down, gated, scale, out, rows, cols, 8u, segs, row, seg);
            break;
        default:
            moe_shared_down_add_nb<8>(w_down, gated, scale, out, rows, cols, batch, segs, row, seg);
            break;
    }
}

template <int NB>
__device__ __forceinline__ void moe_shared_down_add_r2_nb(const unsigned short* w_down, const float* gated,
                                                          const float* scale, float* out, unsigned int rows,
                                                          unsigned int cols, unsigned int batch, unsigned int segs,
                                                          unsigned long long row0, unsigned int seg) {
    float s0[NB];
    float s1[NB];
#pragma unroll
    for (int t = 0; t < NB; ++t) {
        s0[t] = 0.0f;
        s1[t] = 0.0f;
    }
    bool v0 = row0 < rows;
    bool v1 = row0 + 1u < rows;
    if (v0) {
        const unsigned short* wr0 = w_down + (size_t)row0 * cols;
        const unsigned short* wr1 = v1 ? (w_down + (size_t)(row0 + 1u) * cols) : nullptr;
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (unsigned int c = seg * 8; c < cols; c += segs * 8) {
            uint4 b0 = *reinterpret_cast<const uint4*>(wr0 + c);
            uint4 b1 = v1 ? *reinterpret_cast<const uint4*>(wr1 + c) : z;
#pragma unroll
            for (int t = 0; t < NB; ++t) {
                if (t < (int)batch) {
                    const float4* xb = reinterpret_cast<const float4*>(gated + (size_t)t * cols + c);
                    float4 lo = xb[0], hi = xb[1];
                    s0[t] += __uint_as_float(b0.x << 16) * lo.x + __uint_as_float(b0.x & 0xffff0000u) * lo.y
                           + __uint_as_float(b0.y << 16) * lo.z + __uint_as_float(b0.y & 0xffff0000u) * lo.w
                           + __uint_as_float(b0.z << 16) * hi.x + __uint_as_float(b0.z & 0xffff0000u) * hi.y
                           + __uint_as_float(b0.w << 16) * hi.z + __uint_as_float(b0.w & 0xffff0000u) * hi.w;
                    s1[t] += __uint_as_float(b1.x << 16) * lo.x + __uint_as_float(b1.x & 0xffff0000u) * lo.y
                           + __uint_as_float(b1.y << 16) * lo.z + __uint_as_float(b1.y & 0xffff0000u) * lo.w
                           + __uint_as_float(b1.z << 16) * hi.x + __uint_as_float(b1.z & 0xffff0000u) * hi.y
                           + __uint_as_float(b1.w << 16) * hi.z + __uint_as_float(b1.w & 0xffff0000u) * hi.w;
                }
            }
        }
    }
    for (unsigned int offset = segs / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int t = 0; t < NB; ++t) {
            if (t < (int)batch) {
                s0[t] += __shfl_xor_sync(0xffffffffu, s0[t], offset);
                s1[t] += __shfl_xor_sync(0xffffffffu, s1[t], offset);
            }
        }
    }
    if (seg == 0) {
        if (v0) {
#pragma unroll
            for (int t = 0; t < NB; ++t) {
                if (t < (int)batch) out[(size_t)t * rows + row0] += scale[t] * s0[t];
            }
        }
        if (v1) {
#pragma unroll
            for (int t = 0; t < NB; ++t) {
                if (t < (int)batch) out[(size_t)t * rows + row0 + 1u] += scale[t] * s1[t];
            }
        }
    }
}

// Two-rows-per-group fast path for aligned `cols % 8 == 0` shared expert down projections
// (`batch` in 2..=8). Halves `gated` input loads and saturates SMs at `segs = 32`, `blockDim = 128`.
extern "C" __global__ void moe_shared_down_add_r2(const unsigned short* w_down, const float* gated, const float* scale,
                                                  float* out, unsigned int rows, unsigned int cols, unsigned int batch,
                                                  unsigned int segs) {
    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row0 = (thread / segs) * 2u;
    unsigned int seg = (unsigned int)(thread % segs);
    switch (batch) {
        case 2u:
            moe_shared_down_add_r2_nb<2>(w_down, gated, scale, out, rows, cols, 2u, segs, row0, seg);
            break;
        case 4u:
            moe_shared_down_add_r2_nb<4>(w_down, gated, scale, out, rows, cols, 4u, segs, row0, seg);
            break;
        case 8u:
            moe_shared_down_add_r2_nb<8>(w_down, gated, scale, out, rows, cols, 8u, segs, row0, seg);
            break;
        default:
            moe_shared_down_add_r2_nb<8>(w_down, gated, scale, out, rows, cols, batch, segs, row0, seg);
            break;
    }
}

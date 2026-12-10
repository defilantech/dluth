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
    // Vectorized 16-byte float4 + warp-shuffle fast path for wide aligned hidden dims (e.g. 2048).
    if (hidden >= 256u && (hidden & 3u) == 0u && (((size_t)v | (size_t)wg | (size_t)o) & 15u) == 0u) {
        unsigned int h4 = hidden >> 2;
        const float4* v4 = reinterpret_cast<const float4*>(v);
        const float4* w4 = reinterpret_cast<const float4*>(wg);
        float4* o4 = reinterpret_cast<float4*>(o);
        unsigned int lane = threadIdx.x & 31u;
        unsigned int warp = threadIdx.x >> 5;
        if (h4 == 512u && blockDim.x == 256u) {
            float4 a0 = v4[threadIdx.x];
            float4 a1 = v4[threadIdx.x + 256u];
            float sq = (a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w)
                     + (a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if (lane == 0u) part[warp] = sq;
            __syncthreads();
            if (threadIdx.x == 0u) {
                float total = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
                part[0] = 1.0f / sqrtf(total / (float)hidden + eps);
            }
            __syncthreads();
            float scale = part[0];
            float4 g0 = w4[threadIdx.x];
            float4 g1 = w4[threadIdx.x + 256u];
            o4[threadIdx.x] = make_float4(a0.x * scale * (1.0f + g0.x), a0.y * scale * (1.0f + g0.y),
                                          a0.z * scale * (1.0f + g0.z), a0.w * scale * (1.0f + g0.w));
            o4[threadIdx.x + 256u] = make_float4(a1.x * scale * (1.0f + g1.x), a1.y * scale * (1.0f + g1.y),
                                                 a1.z * scale * (1.0f + g1.z), a1.w * scale * (1.0f + g1.w));
            return;
        }
        float sq = 0.0f;
        for (unsigned int i = threadIdx.x; i < h4; i += blockDim.x) {
            float4 a = v4[i];
            sq += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if (lane == 0u) part[warp] = sq;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float total = 0.0f;
            for (unsigned int wi = 0u; wi < (blockDim.x >> 5); ++wi) total += part[wi];
            part[0] = 1.0f / sqrtf(total / (float)hidden + eps);
        }
        __syncthreads();
        float scale = part[0];
        for (unsigned int i = threadIdx.x; i < h4; i += blockDim.x) {
            float4 a = v4[i];
            float4 gw = w4[i];
            o4[i] = make_float4(a.x * scale * (1.0f + gw.x), a.y * scale * (1.0f + gw.y),
                                a.z * scale * (1.0f + gw.z), a.w * scale * (1.0f + gw.w));
        }
        return;
    }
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

template <int NB>
__device__ __forceinline__ void hc_down_block_silu_bf16_nb(
    const unsigned short* wr,
    const float* normed,
    float* low,
    float* logits,
    unsigned int row,
    unsigned int b0,
    unsigned int nb,
    unsigned int lowrank,
    unsigned int block_rows,
    unsigned int cols,
    unsigned int hc,
    unsigned int lane,
    unsigned int warp,
    float (&part)[4][8]
) {
    float acc[NB];
#pragma unroll
    for (int v = 0; v < NB; ++v) acc[v] = 0.0f;
    if ((cols & 7u) == 0u && (((size_t)wr | (size_t)normed) & 15u) == 0u) {
        for (unsigned int c = threadIdx.x * 8u; c < cols; c += 128u * 8u) {
            uint4 bits = *reinterpret_cast<const uint4*>(wr + c);
            float w0 = __uint_as_float(bits.x << 16), w1 = __uint_as_float(bits.x & 0xffff0000u);
            float w2 = __uint_as_float(bits.y << 16), w3 = __uint_as_float(bits.y & 0xffff0000u);
            float w4 = __uint_as_float(bits.z << 16), w5 = __uint_as_float(bits.z & 0xffff0000u);
            float w6 = __uint_as_float(bits.w << 16), w7 = __uint_as_float(bits.w & 0xffff0000u);
#pragma unroll
            for (int v = 0; v < NB; ++v) {
                if (v < (int)nb) {
                    const float4* xb = reinterpret_cast<const float4*>(normed + (size_t)(b0 + (unsigned int)v) * cols + c);
                    float4 lo = xb[0], hi = xb[1];
                    acc[v] += w0 * lo.x + w1 * lo.y + w2 * lo.z + w3 * lo.w + w4 * hi.x + w5 * hi.y + w6 * hi.z
                            + w7 * hi.w;
                }
            }
        }
    } else {
        for (unsigned int c = threadIdx.x; c < cols; c += 128u) {
            float wv = __uint_as_float((unsigned int)wr[c] << 16);
#pragma unroll
            for (int v = 0; v < NB; ++v) {
                if (v < (int)nb) acc[v] += wv * normed[(size_t)(b0 + (unsigned int)v) * cols + c];
            }
        }
    }
#pragma unroll
    for (int v = 0; v < NB; ++v) {
        if (v < (int)nb) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) acc[v] += __shfl_xor_sync(0xffffffffu, acc[v], offset);
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            if (v < (int)nb) part[warp][v] = acc[v];
        }
    }
    __syncthreads();
    if (threadIdx.x < nb) {
        unsigned int v = threadIdx.x;
        float sum = part[0][v] + part[1][v] + part[2][v] + part[3][v];
        if (row < lowrank) {
            float val = sum / (float)hc;
            low[(size_t)(b0 + v) * lowrank + row] = val / (1.0f + expf(-val));
        } else {
            logits[(size_t)(b0 + v) * block_rows + (row - lowrank)] = sum;
        }
    }
}

// Fused BF16 down + optional block-inject projection with SiLU(sum / hc) on the first `lowrank`
// rows and raw dot products on the trailing `block_rows` rows (`0` for final_mixer, `hc` for
// layer mixers). One block of 128 threads (4 warps) per `(row, batch_tile_of_8)` loads each
// BF16 weight row once across up to 8 tokens in the batch.
extern "C" __global__ void hc_down_block_silu_bf16(
    const unsigned short* w,
    const float* normed,
    float* low,
    float* logits,
    unsigned int lowrank,
    unsigned int block_rows,
    unsigned int cols,
    unsigned int hc,
    unsigned int batch
) {
    __shared__ float part[4][8];
    unsigned int row = blockIdx.x;
    unsigned int b0 = blockIdx.y * 8u;
    unsigned int total_rows = lowrank + block_rows;
    if (row >= total_rows || b0 >= batch) return;
    unsigned int nb = batch - b0;
    if (nb > 8u) nb = 8u;
    const unsigned short* wr = w + (size_t)row * cols;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp = threadIdx.x >> 5;

    if (nb == 1u) {
        const float* xv = normed + (size_t)b0 * cols;
        float acc = 0.0f;
        if ((cols & 7u) == 0u && (((size_t)wr | (size_t)xv) & 15u) == 0u) {
            for (unsigned int c = threadIdx.x * 8u; c < cols; c += 128u * 8u) {
                uint4 bits = *reinterpret_cast<const uint4*>(wr + c);
                const float4* xb = reinterpret_cast<const float4*>(xv + c);
                float4 lo = xb[0], hi = xb[1];
                acc += __uint_as_float(bits.x << 16) * lo.x + __uint_as_float(bits.x & 0xffff0000u) * lo.y
                     + __uint_as_float(bits.y << 16) * lo.z + __uint_as_float(bits.y & 0xffff0000u) * lo.w
                     + __uint_as_float(bits.z << 16) * hi.x + __uint_as_float(bits.z & 0xffff0000u) * hi.y
                     + __uint_as_float(bits.w << 16) * hi.z + __uint_as_float(bits.w & 0xffff0000u) * hi.w;
            }
        } else {
            for (unsigned int c = threadIdx.x; c < cols; c += 128u) {
                acc += __uint_as_float((unsigned int)wr[c] << 16) * xv[c];
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, offset);
        if (lane == 0) part[warp][0] = acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            float sum = part[0][0] + part[1][0] + part[2][0] + part[3][0];
            if (row < lowrank) {
                float v = sum / (float)hc;
                low[(size_t)b0 * lowrank + row] = v / (1.0f + expf(-v));
            } else {
                logits[(size_t)b0 * block_rows + (row - lowrank)] = sum;
            }
        }
        return;
    }

    switch (nb) {
        case 2u:
            hc_down_block_silu_bf16_nb<2>(wr, normed, low, logits, row, b0, 2u, lowrank, block_rows, cols, hc, lane,
                                          warp, part);
            break;
        case 4u:
            hc_down_block_silu_bf16_nb<4>(wr, normed, low, logits, row, b0, 4u, lowrank, block_rows, cols, hc, lane,
                                          warp, part);
            break;
        case 8u:
            hc_down_block_silu_bf16_nb<8>(wr, normed, low, logits, row, b0, 8u, lowrank, block_rows, cols, hc, lane,
                                          warp, part);
            break;
        default:
            hc_down_block_silu_bf16_nb<8>(wr, normed, low, logits, row, b0, nb, lowrank, block_rows, cols, hc, lane,
                                          warp, part);
            break;
    }
}

template <int NB>
__device__ __forceinline__ void hc_up_4_256_s8_nb(
    const unsigned short* up,
    const float* lsrc,
    const float* normed,
    float* out,
    unsigned long long col_i,
    unsigned int seg,
    unsigned int b0,
    unsigned int nb,
    unsigned int hidden
) {
    float acc0[NB], acc1[NB], acc2[NB], acc3[NB];
#pragma unroll
    for (int v = 0; v < NB; ++v) {
        acc0[v] = 0.0f;
        acc1[v] = 0.0f;
        acc2[v] = 0.0f;
        acc3[v] = 0.0f;
    }
    if (col_i < hidden) {
        size_t stride = (size_t)hidden * 256u;
        const unsigned short* base_u = up + (size_t)col_i * 256u;
#pragma unroll
        for (unsigned int step = 0u; step < 4u; ++step) {
            unsigned int c = step * 64u + seg * 8u;
            uint4 w0 = *reinterpret_cast<const uint4*>(base_u + c);
            uint4 w1 = *reinterpret_cast<const uint4*>(base_u + stride + c);
            uint4 w2 = *reinterpret_cast<const uint4*>(base_u + 2u * stride + c);
            uint4 w3 = *reinterpret_cast<const uint4*>(base_u + 3u * stride + c);
#pragma unroll
            for (int v = 0; v < NB; ++v) {
                if (v < (int)nb) {
                    const float4* lb = reinterpret_cast<const float4*>(lsrc + (size_t)v * 256u + c);
                    float4 lo = lb[0], hi = lb[1];
                    acc0[v] += __uint_as_float(w0.x << 16) * lo.x + __uint_as_float(w0.x & 0xffff0000u) * lo.y
                             + __uint_as_float(w0.y << 16) * lo.z + __uint_as_float(w0.y & 0xffff0000u) * lo.w
                             + __uint_as_float(w0.z << 16) * hi.x + __uint_as_float(w0.z & 0xffff0000u) * hi.y
                             + __uint_as_float(w0.w << 16) * hi.z + __uint_as_float(w0.w & 0xffff0000u) * hi.w;
                    acc1[v] += __uint_as_float(w1.x << 16) * lo.x + __uint_as_float(w1.x & 0xffff0000u) * lo.y
                             + __uint_as_float(w1.y << 16) * lo.z + __uint_as_float(w1.y & 0xffff0000u) * lo.w
                             + __uint_as_float(w1.z << 16) * hi.x + __uint_as_float(w1.z & 0xffff0000u) * hi.y
                             + __uint_as_float(w1.w << 16) * hi.z + __uint_as_float(w1.w & 0xffff0000u) * hi.w;
                    acc2[v] += __uint_as_float(w2.x << 16) * lo.x + __uint_as_float(w2.x & 0xffff0000u) * lo.y
                             + __uint_as_float(w2.y << 16) * lo.z + __uint_as_float(w2.y & 0xffff0000u) * lo.w
                             + __uint_as_float(w2.z << 16) * hi.x + __uint_as_float(w2.z & 0xffff0000u) * hi.y
                             + __uint_as_float(w2.w << 16) * hi.z + __uint_as_float(w2.w & 0xffff0000u) * hi.w;
                    acc3[v] += __uint_as_float(w3.x << 16) * lo.x + __uint_as_float(w3.x & 0xffff0000u) * lo.y
                             + __uint_as_float(w3.y << 16) * lo.z + __uint_as_float(w3.y & 0xffff0000u) * lo.w
                             + __uint_as_float(w3.z << 16) * hi.x + __uint_as_float(w3.z & 0xffff0000u) * hi.y
                             + __uint_as_float(w3.w << 16) * hi.z + __uint_as_float(w3.w & 0xffff0000u) * hi.w;
                }
            }
        }
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            if (v < (int)nb) {
                acc0[v] += __shfl_xor_sync(0xffffffffu, acc0[v], offset);
                acc1[v] += __shfl_xor_sync(0xffffffffu, acc1[v], offset);
                acc2[v] += __shfl_xor_sync(0xffffffffu, acc2[v], offset);
                acc3[v] += __shfl_xor_sync(0xffffffffu, acc3[v], offset);
            }
        }
    }
    if (seg == 0u && col_i < hidden) {
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            if (v < (int)nb) {
                const float* nbase = normed + (size_t)(b0 + (unsigned int)v) * 4u * hidden + col_i;
                float sum = (1.0f / (1.0f + expf(-acc0[v]))) * nbase[0]
                          + (1.0f / (1.0f + expf(-acc1[v]))) * nbase[hidden]
                          + (1.0f / (1.0f + expf(-acc2[v]))) * nbase[2u * hidden]
                          + (1.0f / (1.0f + expf(-acc3[v]))) * nbase[3u * hidden];
                out[(size_t)(b0 + (unsigned int)v) * hidden + col_i] = sum * 0.25f;
            }
        }
    }
}

template <int NB>
__device__ __forceinline__ void hc_up_4_256_nb(
    const unsigned short* up,
    const float* lsrc,
    const float* normed,
    float* out,
    unsigned long long col_i,
    unsigned int seg,
    unsigned int b0,
    unsigned int nb,
    unsigned int hidden
) {
    float acc0[NB], acc1[NB], acc2[NB], acc3[NB];
#pragma unroll
    for (int v = 0; v < NB; ++v) {
        acc0[v] = 0.0f;
        acc1[v] = 0.0f;
        acc2[v] = 0.0f;
        acc3[v] = 0.0f;
    }
    if (col_i < hidden) {
        unsigned int c = seg * 8u;
        size_t stride = (size_t)hidden * 256u;
        const unsigned short* base_u = up + (size_t)col_i * 256u + c;
        uint4 w0 = *reinterpret_cast<const uint4*>(base_u);
        uint4 w1 = *reinterpret_cast<const uint4*>(base_u + stride);
        uint4 w2 = *reinterpret_cast<const uint4*>(base_u + 2u * stride);
        uint4 w3 = *reinterpret_cast<const uint4*>(base_u + 3u * stride);
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            if (v < (int)nb) {
                const float4* lb = reinterpret_cast<const float4*>(lsrc + (size_t)v * 256u + c);
                float4 lo = lb[0], hi = lb[1];
                acc0[v] = __uint_as_float(w0.x << 16) * lo.x + __uint_as_float(w0.x & 0xffff0000u) * lo.y
                        + __uint_as_float(w0.y << 16) * lo.z + __uint_as_float(w0.y & 0xffff0000u) * lo.w
                        + __uint_as_float(w0.z << 16) * hi.x + __uint_as_float(w0.z & 0xffff0000u) * hi.y
                        + __uint_as_float(w0.w << 16) * hi.z + __uint_as_float(w0.w & 0xffff0000u) * hi.w;
                acc1[v] = __uint_as_float(w1.x << 16) * lo.x + __uint_as_float(w1.x & 0xffff0000u) * lo.y
                        + __uint_as_float(w1.y << 16) * lo.z + __uint_as_float(w1.y & 0xffff0000u) * lo.w
                        + __uint_as_float(w1.z << 16) * hi.x + __uint_as_float(w1.z & 0xffff0000u) * hi.y
                        + __uint_as_float(w1.w << 16) * hi.z + __uint_as_float(w1.w & 0xffff0000u) * hi.w;
                acc2[v] = __uint_as_float(w2.x << 16) * lo.x + __uint_as_float(w2.x & 0xffff0000u) * lo.y
                        + __uint_as_float(w2.y << 16) * lo.z + __uint_as_float(w2.y & 0xffff0000u) * lo.w
                        + __uint_as_float(w2.z << 16) * hi.x + __uint_as_float(w2.z & 0xffff0000u) * hi.y
                        + __uint_as_float(w2.w << 16) * hi.z + __uint_as_float(w2.w & 0xffff0000u) * hi.w;
                acc3[v] = __uint_as_float(w3.x << 16) * lo.x + __uint_as_float(w3.x & 0xffff0000u) * lo.y
                        + __uint_as_float(w3.y << 16) * lo.z + __uint_as_float(w3.y & 0xffff0000u) * lo.w
                        + __uint_as_float(w3.z << 16) * hi.x + __uint_as_float(w3.z & 0xffff0000u) * hi.y
                        + __uint_as_float(w3.w << 16) * hi.z + __uint_as_float(w3.w & 0xffff0000u) * hi.w;
            }
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            if (v < (int)nb) {
                acc0[v] += __shfl_xor_sync(0xffffffffu, acc0[v], offset);
                acc1[v] += __shfl_xor_sync(0xffffffffu, acc1[v], offset);
                acc2[v] += __shfl_xor_sync(0xffffffffu, acc2[v], offset);
                acc3[v] += __shfl_xor_sync(0xffffffffu, acc3[v], offset);
            }
        }
    }
    if (seg == 0u && col_i < hidden) {
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            if (v < (int)nb) {
                const float* nbase = normed + (size_t)(b0 + (unsigned int)v) * 4u * hidden + col_i;
                float sum = (1.0f / (1.0f + expf(-acc0[v]))) * nbase[0]
                          + (1.0f / (1.0f + expf(-acc1[v]))) * nbase[hidden]
                          + (1.0f / (1.0f + expf(-acc2[v]))) * nbase[2u * hidden]
                          + (1.0f / (1.0f + expf(-acc3[v]))) * nbase[3u * hidden];
                out[(size_t)(b0 + (unsigned int)v) * hidden + col_i] = sum * 0.25f;
            }
        }
    }
}

// Fused BF16 up projection + sigmoid + weighted stream mean:
//   out[b, i] = (1 / hc) * sum_{g=0..hc-1} sigmoid(up[g * hidden + i] . low[b]) * normed[b, g, i]
// Eliminates the `[batch, hc * hidden]` intermediate buffer, `hc_act_inplace`, and `hc_mean`.
// Preloads `low` into shared memory when `nb * lowrank <= 2048` and loops over up to 8 tokens
// per block so each BF16 row of `up` is read once across the verify batch.
// Launched with `grid = ((hidden * segs + 255) / 256, batch.div_ceil(8), 1)`, block 256.
extern "C" __global__ void hc_up_sigmoid_mean_bf16(
    const unsigned short* up,
    const float* low,
    const float* normed,
    float* out,
    unsigned int hc,
    unsigned int hidden,
    unsigned int lowrank,
    unsigned int batch,
    unsigned int segs
) {
    __shared__ float s_low[2048];
    unsigned int b0 = blockIdx.y * 8u;
    if (b0 >= batch) return;
    unsigned int nb = batch - b0;
    if (nb > 8u) nb = 8u;
    unsigned int total_low = nb * lowrank;
    bool use_shared = total_low <= 2048u;
    if (use_shared) {
        const float* lbase = low + (size_t)b0 * lowrank;
        for (unsigned int i = threadIdx.x; i < total_low; i += blockDim.x) s_low[i] = lbase[i];
        __syncthreads();
    }

    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long col_i = thread / segs;
    unsigned int seg = (unsigned int)(thread % segs);
    const float* lsrc = use_shared ? s_low : (low + (size_t)b0 * lowrank);
    bool aligned = ((lowrank & 7u) == 0u) && ((((size_t)up | (size_t)lsrc) & 15u) == 0u);

    if (nb == 1u) {
        if (hc == 4u && aligned && lowrank == 256u && segs == 32u) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (col_i < hidden) {
                unsigned int c = seg * 8u;
                const float4* lb = reinterpret_cast<const float4*>(lsrc + c);
                float4 lo = lb[0], hi = lb[1];
                size_t stride = (size_t)hidden * 256u;
                const unsigned short* base_u = up + (size_t)col_i * 256u + c;
                // Issue all four stream weight loads in parallel before computing dots and shuffles.
                uint4 b0 = *reinterpret_cast<const uint4*>(base_u);
                uint4 b1 = *reinterpret_cast<const uint4*>(base_u + stride);
                uint4 b2 = *reinterpret_cast<const uint4*>(base_u + 2u * stride);
                uint4 b3 = *reinterpret_cast<const uint4*>(base_u + 3u * stride);
                acc0 = __uint_as_float(b0.x << 16) * lo.x + __uint_as_float(b0.x & 0xffff0000u) * lo.y
                     + __uint_as_float(b0.y << 16) * lo.z + __uint_as_float(b0.y & 0xffff0000u) * lo.w
                     + __uint_as_float(b0.z << 16) * hi.x + __uint_as_float(b0.z & 0xffff0000u) * hi.y
                     + __uint_as_float(b0.w << 16) * hi.z + __uint_as_float(b0.w & 0xffff0000u) * hi.w;
                acc1 = __uint_as_float(b1.x << 16) * lo.x + __uint_as_float(b1.x & 0xffff0000u) * lo.y
                     + __uint_as_float(b1.y << 16) * lo.z + __uint_as_float(b1.y & 0xffff0000u) * lo.w
                     + __uint_as_float(b1.z << 16) * hi.x + __uint_as_float(b1.z & 0xffff0000u) * hi.y
                     + __uint_as_float(b1.w << 16) * hi.z + __uint_as_float(b1.w & 0xffff0000u) * hi.w;
                acc2 = __uint_as_float(b2.x << 16) * lo.x + __uint_as_float(b2.x & 0xffff0000u) * lo.y
                     + __uint_as_float(b2.y << 16) * lo.z + __uint_as_float(b2.y & 0xffff0000u) * lo.w
                     + __uint_as_float(b2.z << 16) * hi.x + __uint_as_float(b2.z & 0xffff0000u) * hi.y
                     + __uint_as_float(b2.w << 16) * hi.z + __uint_as_float(b2.w & 0xffff0000u) * hi.w;
                acc3 = __uint_as_float(b3.x << 16) * lo.x + __uint_as_float(b3.x & 0xffff0000u) * lo.y
                     + __uint_as_float(b3.y << 16) * lo.z + __uint_as_float(b3.y & 0xffff0000u) * lo.w
                     + __uint_as_float(b3.z << 16) * hi.x + __uint_as_float(b3.z & 0xffff0000u) * hi.y
                     + __uint_as_float(b3.w << 16) * hi.z + __uint_as_float(b3.w & 0xffff0000u) * hi.w;
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, offset);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, offset);
                acc2 += __shfl_xor_sync(0xffffffffu, acc2, offset);
                acc3 += __shfl_xor_sync(0xffffffffu, acc3, offset);
            }
            if (seg == 0 && col_i < hidden) {
                const float* nb = normed + (size_t)b0 * 4u * hidden + col_i;
                float sum = (1.0f / (1.0f + expf(-acc0))) * nb[0]
                          + (1.0f / (1.0f + expf(-acc1))) * nb[hidden]
                          + (1.0f / (1.0f + expf(-acc2))) * nb[2u * hidden]
                          + (1.0f / (1.0f + expf(-acc3))) * nb[3u * hidden];
                out[(size_t)b0 * hidden + col_i] = sum * 0.25f;
            }
            return;
        }
        float out_sum = 0.0f;
        for (unsigned int g = 0; g < hc; ++g) {
            float acc = 0.0f;
            if (col_i < hidden) {
                const unsigned short* ur = up + (size_t)(g * hidden + col_i) * lowrank;
                if (aligned) {
                    for (unsigned int c = seg * 8u; c < lowrank; c += segs * 8u) {
                        uint4 bits = *reinterpret_cast<const uint4*>(ur + c);
                        const float4* lb = reinterpret_cast<const float4*>(lsrc + c);
                        float4 lo = lb[0], hi = lb[1];
                        acc += __uint_as_float(bits.x << 16) * lo.x + __uint_as_float(bits.x & 0xffff0000u) * lo.y
                             + __uint_as_float(bits.y << 16) * lo.z + __uint_as_float(bits.y & 0xffff0000u) * lo.w
                             + __uint_as_float(bits.z << 16) * hi.x + __uint_as_float(bits.z & 0xffff0000u) * hi.y
                             + __uint_as_float(bits.w << 16) * hi.z + __uint_as_float(bits.w & 0xffff0000u) * hi.w;
                    }
                } else {
                    unsigned int begin = (unsigned int)((unsigned long long)seg * lowrank / segs);
                    unsigned int end = (unsigned int)((unsigned long long)(seg + 1) * lowrank / segs);
                    for (unsigned int c = begin; c < end; ++c) {
                        acc += __uint_as_float((unsigned int)ur[c] << 16) * lsrc[c];
                    }
                }
            }
            for (unsigned int offset = segs / 2; offset > 0; offset /= 2)
                acc += __shfl_xor_sync(0xffffffffu, acc, offset);
            if (seg == 0 && col_i < hidden) {
                float w = 1.0f / (1.0f + expf(-acc));
                out_sum += w * normed[((size_t)b0 * hc + g) * hidden + col_i];
            }
        }
        if (seg == 0 && col_i < hidden) out[(size_t)b0 * hidden + col_i] = out_sum / (float)hc;
        return;
    }

    if (hc == 4u && aligned && lowrank == 256u && segs == 8u) {
        switch (nb) {
            case 2u:
                hc_up_4_256_s8_nb<2>(up, lsrc, normed, out, col_i, seg, b0, 2u, hidden);
                return;
            case 4u:
                hc_up_4_256_s8_nb<4>(up, lsrc, normed, out, col_i, seg, b0, 4u, hidden);
                return;
            case 8u:
                hc_up_4_256_s8_nb<8>(up, lsrc, normed, out, col_i, seg, b0, 8u, hidden);
                return;
            default:
                hc_up_4_256_s8_nb<8>(up, lsrc, normed, out, col_i, seg, b0, nb, hidden);
                return;
        }
    }
    if (hc == 4u && aligned && lowrank == 256u && segs == 32u) {
        switch (nb) {
            case 2u:
                hc_up_4_256_nb<2>(up, lsrc, normed, out, col_i, seg, b0, 2u, hidden);
                return;
            case 4u:
                hc_up_4_256_nb<4>(up, lsrc, normed, out, col_i, seg, b0, 4u, hidden);
                return;
            case 8u:
                hc_up_4_256_nb<8>(up, lsrc, normed, out, col_i, seg, b0, 8u, hidden);
                return;
            default:
                hc_up_4_256_nb<8>(up, lsrc, normed, out, col_i, seg, b0, nb, hidden);
                return;
        }
    }

    float out_sum[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) out_sum[v] = 0.0f;
    for (unsigned int g = 0; g < hc; ++g) {
        float acc[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) acc[v] = 0.0f;
        if (col_i < hidden) {
            const unsigned short* ur = up + (size_t)(g * hidden + col_i) * lowrank;
            if (aligned) {
                for (unsigned int c = seg * 8u; c < lowrank; c += segs * 8u) {
                    uint4 bits = *reinterpret_cast<const uint4*>(ur + c);
                    float w0 = __uint_as_float(bits.x << 16), w1 = __uint_as_float(bits.x & 0xffff0000u);
                    float w2 = __uint_as_float(bits.y << 16), w3 = __uint_as_float(bits.y & 0xffff0000u);
                    float w4 = __uint_as_float(bits.z << 16), w5 = __uint_as_float(bits.z & 0xffff0000u);
                    float w6 = __uint_as_float(bits.w << 16), w7 = __uint_as_float(bits.w & 0xffff0000u);
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        if (v < (int)nb) {
                            const float4* lb = reinterpret_cast<const float4*>(lsrc + (size_t)v * lowrank + c);
                            float4 lo = lb[0], hi = lb[1];
                            acc[v] += w0 * lo.x + w1 * lo.y + w2 * lo.z + w3 * lo.w + w4 * hi.x + w5 * hi.y + w6 * hi.z
                                    + w7 * hi.w;
                        }
                    }
                }
            } else {
                unsigned int begin = (unsigned int)((unsigned long long)seg * lowrank / segs);
                unsigned int end = (unsigned int)((unsigned long long)(seg + 1) * lowrank / segs);
                for (unsigned int c = begin; c < end; ++c) {
                    float wv = __uint_as_float((unsigned int)ur[c] << 16);
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        if (v < (int)nb) acc[v] += wv * lsrc[(size_t)v * lowrank + c];
                    }
                }
            }
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            if (v < (int)nb) {
                for (unsigned int offset = segs / 2; offset > 0; offset /= 2)
                    acc[v] += __shfl_xor_sync(0xffffffffu, acc[v], offset);
            }
        }
        if (seg == 0 && col_i < hidden) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                if (v < (int)nb) {
                    float w = 1.0f / (1.0f + expf(-acc[v]));
                    out_sum[v] += w * normed[((size_t)(b0 + (unsigned int)v) * hc + g) * hidden + col_i];
                }
            }
        }
    }
    if (seg == 0 && col_i < hidden) {
        float inv_hc = 1.0f / (float)hc;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            if (v < (int)nb) out[(size_t)(b0 + (unsigned int)v) * hidden + col_i] = out_sum[v] * inv_hc;
        }
    }
}

// Four-rows-per-block variant of `hc_down_block_silu_bf16` for `batch > 1`, cutting L2 traffic on
// `normed` (`batch * cols * 4` = 256 KB at `B = 8`) by 4x while keeping all accumulators in registers.
template <int NB>
__device__ __forceinline__ void hc_down_r4_nb(
    const unsigned short* w,
    const float* normed,
    float* low,
    float* logits,
    unsigned int row0,
    unsigned int total_rows,
    unsigned int b0,
    unsigned int nb,
    unsigned int lowrank,
    unsigned int block_rows,
    unsigned int cols,
    unsigned int hc,
    unsigned int lane,
    unsigned int warp,
    float (&part)[4][4][8]
) {
    bool v0 = row0 < total_rows;
    bool v1 = row0 + 1u < total_rows;
    bool v2 = row0 + 2u < total_rows;
    bool v3 = row0 + 3u < total_rows;
    const unsigned short* wr0 = v0 ? (w + (size_t)row0 * cols) : nullptr;
    const unsigned short* wr1 = v1 ? (w + (size_t)(row0 + 1u) * cols) : nullptr;
    const unsigned short* wr2 = v2 ? (w + (size_t)(row0 + 2u) * cols) : nullptr;
    const unsigned short* wr3 = v3 ? (w + (size_t)(row0 + 3u) * cols) : nullptr;
    float acc0[NB], acc1[NB], acc2[NB], acc3[NB];
#pragma unroll
    for (int v = 0; v < NB; ++v) {
        acc0[v] = 0.0f;
        acc1[v] = 0.0f;
        acc2[v] = 0.0f;
        acc3[v] = 0.0f;
    }
    if ((cols & 7u) == 0u && (((size_t)w | (size_t)normed) & 15u) == 0u) {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (unsigned int c = threadIdx.x * 8u; c < cols; c += 128u * 8u) {
            uint4 w0 = v0 ? *reinterpret_cast<const uint4*>(wr0 + c) : z;
            uint4 w1 = v1 ? *reinterpret_cast<const uint4*>(wr1 + c) : z;
            uint4 w2 = v2 ? *reinterpret_cast<const uint4*>(wr2 + c) : z;
            uint4 w3 = v3 ? *reinterpret_cast<const uint4*>(wr3 + c) : z;
#pragma unroll
            for (int v = 0; v < NB; ++v) {
                if (v < (int)nb) {
                    const float4* xb =
                        reinterpret_cast<const float4*>(normed + (size_t)(b0 + (unsigned int)v) * cols + c);
                    float4 lo = xb[0], hi = xb[1];
                    acc0[v] += __uint_as_float(w0.x << 16) * lo.x + __uint_as_float(w0.x & 0xffff0000u) * lo.y
                             + __uint_as_float(w0.y << 16) * lo.z + __uint_as_float(w0.y & 0xffff0000u) * lo.w
                             + __uint_as_float(w0.z << 16) * hi.x + __uint_as_float(w0.z & 0xffff0000u) * hi.y
                             + __uint_as_float(w0.w << 16) * hi.z + __uint_as_float(w0.w & 0xffff0000u) * hi.w;
                    acc1[v] += __uint_as_float(w1.x << 16) * lo.x + __uint_as_float(w1.x & 0xffff0000u) * lo.y
                             + __uint_as_float(w1.y << 16) * lo.z + __uint_as_float(w1.y & 0xffff0000u) * lo.w
                             + __uint_as_float(w1.z << 16) * hi.x + __uint_as_float(w1.z & 0xffff0000u) * hi.y
                             + __uint_as_float(w1.w << 16) * hi.z + __uint_as_float(w1.w & 0xffff0000u) * hi.w;
                    acc2[v] += __uint_as_float(w2.x << 16) * lo.x + __uint_as_float(w2.x & 0xffff0000u) * lo.y
                             + __uint_as_float(w2.y << 16) * lo.z + __uint_as_float(w2.y & 0xffff0000u) * lo.w
                             + __uint_as_float(w2.z << 16) * hi.x + __uint_as_float(w2.z & 0xffff0000u) * hi.y
                             + __uint_as_float(w2.w << 16) * hi.z + __uint_as_float(w2.w & 0xffff0000u) * hi.w;
                    acc3[v] += __uint_as_float(w3.x << 16) * lo.x + __uint_as_float(w3.x & 0xffff0000u) * lo.y
                             + __uint_as_float(w3.y << 16) * lo.z + __uint_as_float(w3.y & 0xffff0000u) * lo.w
                             + __uint_as_float(w3.z << 16) * hi.x + __uint_as_float(w3.z & 0xffff0000u) * hi.y
                             + __uint_as_float(w3.w << 16) * hi.z + __uint_as_float(w3.w & 0xffff0000u) * hi.w;
                }
            }
        }
    } else {
        for (unsigned int c = threadIdx.x; c < cols; c += 128u) {
            float f0 = v0 ? __uint_as_float((unsigned int)wr0[c] << 16) : 0.0f;
            float f1 = v1 ? __uint_as_float((unsigned int)wr1[c] << 16) : 0.0f;
            float f2 = v2 ? __uint_as_float((unsigned int)wr2[c] << 16) : 0.0f;
            float f3 = v3 ? __uint_as_float((unsigned int)wr3[c] << 16) : 0.0f;
#pragma unroll
            for (int v = 0; v < NB; ++v) {
                if (v < (int)nb) {
                    float xv = normed[(size_t)(b0 + (unsigned int)v) * cols + c];
                    acc0[v] += f0 * xv;
                    acc1[v] += f1 * xv;
                    acc2[v] += f2 * xv;
                    acc3[v] += f3 * xv;
                }
            }
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            if (v < (int)nb) {
                acc0[v] += __shfl_xor_sync(0xffffffffu, acc0[v], offset);
                acc1[v] += __shfl_xor_sync(0xffffffffu, acc1[v], offset);
                acc2[v] += __shfl_xor_sync(0xffffffffu, acc2[v], offset);
                acc3[v] += __shfl_xor_sync(0xffffffffu, acc3[v], offset);
            }
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            if (v < (int)nb) {
                part[0][warp][v] = acc0[v];
                part[1][warp][v] = acc1[v];
                part[2][warp][v] = acc2[v];
                part[3][warp][v] = acc3[v];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 4u * nb) {
        unsigned int r = threadIdx.x / nb;
        unsigned int v = threadIdx.x % nb;
        unsigned int row = row0 + r;
        if (row < total_rows) {
            float sum = part[r][0][v] + part[r][1][v] + part[r][2][v] + part[r][3][v];
            if (row < lowrank) {
                float val = sum / (float)hc;
                low[(size_t)(b0 + v) * lowrank + row] = val / (1.0f + expf(-val));
            } else {
                logits[(size_t)(b0 + v) * block_rows + (row - lowrank)] = sum;
            }
        }
    }
}

extern "C" __global__ void hc_down_block_silu_bf16_r4(
    const unsigned short* w,
    const float* normed,
    float* low,
    float* logits,
    unsigned int lowrank,
    unsigned int block_rows,
    unsigned int cols,
    unsigned int hc,
    unsigned int batch
) {
    __shared__ float part[4][4][8];
    unsigned int row0 = blockIdx.x * 4u;
    unsigned int b0 = blockIdx.y * 8u;
    unsigned int total_rows = lowrank + block_rows;
    if (row0 >= total_rows || b0 >= batch) return;
    unsigned int nb = batch - b0;
    if (nb > 8u) nb = 8u;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp = threadIdx.x >> 5;
    switch (nb) {
        case 2u:
            hc_down_r4_nb<2>(w, normed, low, logits, row0, total_rows, b0, 2u, lowrank, block_rows, cols, hc, lane,
                             warp, part);
            break;
        case 4u:
            hc_down_r4_nb<4>(w, normed, low, logits, row0, total_rows, b0, 4u, lowrank, block_rows, cols, hc, lane,
                             warp, part);
            break;
        case 8u:
            hc_down_r4_nb<8>(w, normed, low, logits, row0, total_rows, b0, 8u, lowrank, block_rows, cols, hc, lane,
                             warp, part);
            break;
        default:
            hc_down_r4_nb<8>(w, normed, low, logits, row0, total_rows, b0, nb, lowrank, block_rows, cols, hc, lane,
                             warp, part);
            break;
    }
}

// Dedicated low-register (63 regs vs 128 in the generic kernel) fused BF16 up + sigmoid + mean
// for `hc == 4, lowrank == 256, batch > 1`, processing 2 streams per pass at `segs = 16`,
// `blockDim = 128` (`256` blocks for `hidden = 2048`) with `float4` preload of `s_low`.
template <int NB>
__device__ __forceinline__ void hc_up_4_256_2x2_nb(
    const unsigned short* up,
    const float* s_low,
    const float* normed,
    float* out,
    unsigned long long col_i,
    unsigned int seg,
    unsigned int b0,
    unsigned int nb,
    unsigned int hidden
) {
    size_t stride = (size_t)hidden * 256u;
    const unsigned short* base_u = up + (size_t)col_i * 256u;
    float out_sum[NB];
#pragma unroll
    for (int v = 0; v < NB; ++v) out_sum[v] = 0.0f;

#pragma unroll
    for (unsigned int pair = 0u; pair < 2u; ++pair) {
        float acc0[NB], acc1[NB];
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            acc0[v] = 0.0f;
            acc1[v] = 0.0f;
        }
        if (col_i < hidden) {
            const unsigned short* u0 = base_u + (size_t)(pair * 2u) * stride;
            const unsigned short* u1 = u0 + stride;
#pragma unroll
            for (unsigned int step = 0u; step < 2u; ++step) {
                unsigned int c = (step * 16u + seg) * 8u;
                uint4 w0 = *reinterpret_cast<const uint4*>(u0 + c);
                uint4 w1 = *reinterpret_cast<const uint4*>(u1 + c);
#pragma unroll
                for (int v = 0; v < NB; ++v) {
                    if (v < (int)nb) {
                        const float4* lb = reinterpret_cast<const float4*>(s_low + (size_t)v * 256u + c);
                        float4 lo = lb[0], hi = lb[1];
                        acc0[v] += __uint_as_float(w0.x << 16) * lo.x + __uint_as_float(w0.x & 0xffff0000u) * lo.y
                                 + __uint_as_float(w0.y << 16) * lo.z + __uint_as_float(w0.y & 0xffff0000u) * lo.w
                                 + __uint_as_float(w0.z << 16) * hi.x + __uint_as_float(w0.z & 0xffff0000u) * hi.y
                                 + __uint_as_float(w0.w << 16) * hi.z + __uint_as_float(w0.w & 0xffff0000u) * hi.w;
                        acc1[v] += __uint_as_float(w1.x << 16) * lo.x + __uint_as_float(w1.x & 0xffff0000u) * lo.y
                                 + __uint_as_float(w1.y << 16) * lo.z + __uint_as_float(w1.y & 0xffff0000u) * lo.w
                                 + __uint_as_float(w1.z << 16) * hi.x + __uint_as_float(w1.z & 0xffff0000u) * hi.y
                                 + __uint_as_float(w1.w << 16) * hi.z + __uint_as_float(w1.w & 0xffff0000u) * hi.w;
                    }
                }
            }
        }
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
#pragma unroll
            for (int v = 0; v < NB; ++v) {
                if (v < (int)nb) {
                    acc0[v] += __shfl_xor_sync(0xffffffffu, acc0[v], offset);
                    acc1[v] += __shfl_xor_sync(0xffffffffu, acc1[v], offset);
                }
            }
        }
        if (seg == 0u && col_i < hidden) {
#pragma unroll
            for (int v = 0; v < NB; ++v) {
                if (v < (int)nb) {
                    const float* nbase = normed + (size_t)(b0 + (unsigned int)v) * 4u * hidden + col_i;
                    out_sum[v] += (1.0f / (1.0f + expf(-acc0[v]))) * nbase[(pair * 2u) * hidden]
                                + (1.0f / (1.0f + expf(-acc1[v]))) * nbase[(pair * 2u + 1u) * hidden];
                }
            }
        }
    }
    if (seg == 0u && col_i < hidden) {
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            if (v < (int)nb) out[(size_t)(b0 + (unsigned int)v) * hidden + col_i] = out_sum[v] * 0.25f;
        }
    }
}

extern "C" __global__ void hc_up_sigmoid_mean_bf16_4_256(
    const unsigned short* up,
    const float* low,
    const float* normed,
    float* out,
    unsigned int hidden,
    unsigned int batch
) {
    __shared__ float s_low[2048];
    unsigned int b0 = blockIdx.y * 8u;
    if (b0 >= batch) return;
    unsigned int nb = batch - b0;
    if (nb > 8u) nb = 8u;
    unsigned int total_low4 = (nb * 256u) >> 2;
    const float4* lbase4 = reinterpret_cast<const float4*>(low + (size_t)b0 * 256u);
    float4* slow4 = reinterpret_cast<float4*>(s_low);
    for (unsigned int i = threadIdx.x; i < total_low4; i += blockDim.x) slow4[i] = lbase4[i];
    __syncthreads();

    unsigned long long thread = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long col_i = thread >> 4;
    unsigned int seg = (unsigned int)(thread & 15u);
    switch (nb) {
        case 2u:
            hc_up_4_256_2x2_nb<2>(up, s_low, normed, out, col_i, seg, b0, 2u, hidden);
            break;
        case 4u:
            hc_up_4_256_2x2_nb<4>(up, s_low, normed, out, col_i, seg, b0, 4u, hidden);
            break;
        case 8u:
            hc_up_4_256_2x2_nb<8>(up, s_low, normed, out, col_i, seg, b0, 8u, hidden);
            break;
        default:
            hc_up_4_256_2x2_nb<8>(up, s_low, normed, out, col_i, seg, b0, nb, hidden);
            break;
    }
}

// Two-rows-per-block variant of `hc_down_block_silu_bf16` for `batch > 1` (`blockDim = 256`,
// 8 warps/block). Doubles block count (130 vs 65 on Qwen4-35B) and halves register pressure
// (55 regs vs 102 in `r4`) while still halving `normed` L2 traffic vs 1-row-per-block.
template <int NB>
__device__ __forceinline__ void hc_down_r2_nb(
    const unsigned short* w,
    const float* normed,
    float* low,
    float* logits,
    unsigned int row0,
    unsigned int total_rows,
    unsigned int b0,
    unsigned int nb,
    unsigned int lowrank,
    unsigned int block_rows,
    unsigned int cols,
    unsigned int hc,
    unsigned int lane,
    unsigned int warp,
    float (&part)[2][8][8]
) {
    bool v0 = row0 < total_rows;
    bool v1 = row0 + 1u < total_rows;
    const unsigned short* wr0 = v0 ? (w + (size_t)row0 * cols) : nullptr;
    const unsigned short* wr1 = v1 ? (w + (size_t)(row0 + 1u) * cols) : nullptr;
    float acc0[NB], acc1[NB];
#pragma unroll
    for (int v = 0; v < NB; ++v) {
        acc0[v] = 0.0f;
        acc1[v] = 0.0f;
    }
    if ((cols & 7u) == 0u && (((size_t)w | (size_t)normed) & 15u) == 0u) {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (unsigned int c = threadIdx.x * 8u; c < cols; c += 256u * 8u) {
            uint4 w0 = v0 ? *reinterpret_cast<const uint4*>(wr0 + c) : z;
            uint4 w1 = v1 ? *reinterpret_cast<const uint4*>(wr1 + c) : z;
#pragma unroll
            for (int v = 0; v < NB; ++v) {
                if (v < (int)nb) {
                    const float4* xb =
                        reinterpret_cast<const float4*>(normed + (size_t)(b0 + (unsigned int)v) * cols + c);
                    float4 lo = xb[0], hi = xb[1];
                    acc0[v] += __uint_as_float(w0.x << 16) * lo.x + __uint_as_float(w0.x & 0xffff0000u) * lo.y
                             + __uint_as_float(w0.y << 16) * lo.z + __uint_as_float(w0.y & 0xffff0000u) * lo.w
                             + __uint_as_float(w0.z << 16) * hi.x + __uint_as_float(w0.z & 0xffff0000u) * hi.y
                             + __uint_as_float(w0.w << 16) * hi.z + __uint_as_float(w0.w & 0xffff0000u) * hi.w;
                    acc1[v] += __uint_as_float(w1.x << 16) * lo.x + __uint_as_float(w1.x & 0xffff0000u) * lo.y
                             + __uint_as_float(w1.y << 16) * lo.z + __uint_as_float(w1.y & 0xffff0000u) * lo.w
                             + __uint_as_float(w1.z << 16) * hi.x + __uint_as_float(w1.z & 0xffff0000u) * hi.y
                             + __uint_as_float(w1.w << 16) * hi.z + __uint_as_float(w1.w & 0xffff0000u) * hi.w;
                }
            }
        }
    } else {
        for (unsigned int c = threadIdx.x; c < cols; c += 256u) {
            float f0 = v0 ? __uint_as_float((unsigned int)wr0[c] << 16) : 0.0f;
            float f1 = v1 ? __uint_as_float((unsigned int)wr1[c] << 16) : 0.0f;
#pragma unroll
            for (int v = 0; v < NB; ++v) {
                if (v < (int)nb) {
                    float xv = normed[(size_t)(b0 + (unsigned int)v) * cols + c];
                    acc0[v] += f0 * xv;
                    acc1[v] += f1 * xv;
                }
            }
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            if (v < (int)nb) {
                acc0[v] += __shfl_xor_sync(0xffffffffu, acc0[v], offset);
                acc1[v] += __shfl_xor_sync(0xffffffffu, acc1[v], offset);
            }
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (int v = 0; v < NB; ++v) {
            if (v < (int)nb) {
                part[0][warp][v] = acc0[v];
                part[1][warp][v] = acc1[v];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 2u * nb) {
        unsigned int r = threadIdx.x / nb;
        unsigned int v = threadIdx.x % nb;
        unsigned int row = row0 + r;
        if (row < total_rows) {
            float sum = part[r][0][v] + part[r][1][v] + part[r][2][v] + part[r][3][v]
                      + part[r][4][v] + part[r][5][v] + part[r][6][v] + part[r][7][v];
            if (row < lowrank) {
                float val = sum / (float)hc;
                low[(size_t)(b0 + v) * lowrank + row] = val / (1.0f + expf(-val));
            } else {
                logits[(size_t)(b0 + v) * block_rows + (row - lowrank)] = sum;
            }
        }
    }
}

extern "C" __global__ void hc_down_block_silu_bf16_r2(
    const unsigned short* w,
    const float* normed,
    float* low,
    float* logits,
    unsigned int lowrank,
    unsigned int block_rows,
    unsigned int cols,
    unsigned int hc,
    unsigned int batch
) {
    __shared__ float part[2][8][8];
    unsigned int row0 = blockIdx.x * 2u;
    unsigned int b0 = blockIdx.y * 8u;
    unsigned int total_rows = lowrank + block_rows;
    if (row0 >= total_rows || b0 >= batch) return;
    unsigned int nb = batch - b0;
    if (nb > 8u) nb = 8u;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp = threadIdx.x >> 5;
    switch (nb) {
        case 2u:
            hc_down_r2_nb<2>(w, normed, low, logits, row0, total_rows, b0, 2u, lowrank, block_rows, cols, hc, lane,
                             warp, part);
            break;
        case 4u:
            hc_down_r2_nb<4>(w, normed, low, logits, row0, total_rows, b0, 4u, lowrank, block_rows, cols, hc, lane,
                             warp, part);
            break;
        case 8u:
            hc_down_r2_nb<8>(w, normed, low, logits, row0, total_rows, b0, 8u, lowrank, block_rows, cols, hc, lane,
                             warp, part);
            break;
        default:
            hc_down_r2_nb<8>(w, normed, low, logits, row0, total_rows, b0, nb, lowrank, block_rows, cols, hc, lane,
                             warp, part);
            break;
    }
}

// Splits a fused `[batch, lowrank + block_rows]` prefill projection into `low[batch, lowrank]`
// (with `silu(v / hc)`) and `logits[batch, block_rows]` so `hc_mix_batch` caches `logits` for
// `hc_inject_batch` without re-normalizing or re-packing `normed`.
extern "C" __global__ void hc_split_down_block_silu(const float* fused, float* low, float* logits,
                                                    unsigned int lowrank, unsigned int block_rows, unsigned int hc,
                                                    unsigned int batch) {
    unsigned int total_rows = lowrank + block_rows;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * total_rows;
    if (idx >= total) return;
    unsigned int t = (unsigned int)(idx / total_rows);
    unsigned int r = (unsigned int)(idx % total_rows);
    float val = fused[idx];
    if (r < lowrank) {
        float v = val / (float)hc;
        low[(size_t)t * lowrank + r] = v / (1.0f + expf(-v));
    } else {
        logits[(size_t)t * block_rows + (r - lowrank)] = val;
    }
}

#include "common.cuh"

// Fused tensor-core BF16 `up` projection + `sigmoid` + weighted stream mean directly into
// `out[batch, hidden]` for wide prefill batches (`batch > 16`, `hidden % 16 == 0`,
// `lowrank % 16 == 0`, 16-byte aligned `up`). Eliminates materializing the `[batch, hc * hidden]`
// weights tensor (~32 MB per mixer at batch 1,024) and the separate `hc_act_inplace` and
// `hc_mean` launches.
//
// Each 256-thread CTA computes a 64-hidden-col by 64-token tile across all `hc` streams:
//   - Outer loop over streams `g = 0..hc`, inner loop over `lowrank` in steps of `HCU_BK = 32`.
//   - `low` is split into two BF16 pieces (`bf16_two`, ~17 significant bits) and multiplied
//     against BF16 `up` via `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
//   - After each stream finishes, `sigmoid(dot) * normed[t, g, i]` is accumulated directly in
//     registers into `mean_acc`, and divided by `hc` on writeout to `out[t, i]`.
// Static shared memory: 15,360 B (15 KB).
// Grid: (ceil(hidden / 64), ceil(batch / 64), 1), block: (256, 1, 1).
#define HCU_BM 64
#define HCU_BN 64
#define HCU_BK 32
#define HCU_STRIDE 40

__device__ __forceinline__ void hc_mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3, unsigned int a0,
                                                     unsigned int a1, unsigned int a2, unsigned int a3,
                                                     unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void hc_up_sigmoid_mean_bf16_wide(const unsigned short* up, const float* low,
                                                        const float* normed, float* out, unsigned int hc,
                                                        unsigned int hidden, unsigned int lowrank,
                                                        unsigned int batch) {
    __shared__ __align__(16) unsigned short w_sh[HCU_BM][HCU_STRIDE];
    __shared__ __align__(16) unsigned short l_hi[HCU_BN][HCU_STRIDE];
    __shared__ __align__(16) unsigned short l_lo[HCU_BN][HCU_STRIDE];

    unsigned int tid = threadIdx.x;
    unsigned int i0 = blockIdx.x * HCU_BM;
    unsigned int t0 = blockIdx.y * HCU_BN;
    if (i0 >= hidden || t0 >= batch) return;

    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int warp_m = warp >> 1;  // 0..3 -> 16 hidden cols per warp
    unsigned int warp_n = warp & 1u;  // 0..1 -> 32 tokens per warp
    unsigned int group = lane >> 2;   // 0..7
    unsigned int tin = lane & 3u;     // 0..3
    unsigned int m_base = warp_m * 16u;
    unsigned int n_base = warp_n * 32u;
    unsigned int i_row0 = i0 + m_base + group;
    unsigned int i_row1 = i_row0 + 8u;

    float mean_acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        mean_acc[nt][0] = 0.0f;
        mean_acc[nt][1] = 0.0f;
        mean_acc[nt][2] = 0.0f;
        mean_acc[nt][3] = 0.0f;
    }

    for (unsigned int g = 0u; g < hc; ++g) {
        float dot[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            dot[nt][0] = 0.0f;
            dot[nt][1] = 0.0f;
            dot[nt][2] = 0.0f;
            dot[nt][3] = 0.0f;
        }

        const unsigned short* up_g = up + (size_t)g * hidden * lowrank;
        for (unsigned int k0 = 0u; k0 < lowrank; k0 += HCU_BK) {
            unsigned int k_tile = (lowrank - k0 < HCU_BK) ? (lowrank - k0) : HCU_BK;
            // 64 rows x 32 halfs = 256 16-byte loads -> 1 uint4 load per thread.
            {
                unsigned int mr = tid >> 2;
                unsigned int seg = tid & 3u;
                unsigned int kc = seg * 8u;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (i0 + mr < hidden && kc < k_tile) {
                    v = *reinterpret_cast<const uint4*>(up_g + (size_t)(i0 + mr) * lowrank + k0 + kc);
                }
                *reinterpret_cast<uint4*>(&w_sh[mr][kc]) = v;
            }
            // 64 tokens x 32 floats -> 8 floats per thread, split into two BF16 pieces.
            for (unsigned int idx = tid; idx < HCU_BN * HCU_BK; idx += 256u) {
                unsigned int tr = idx >> 5;
                unsigned int kc = idx & 31u;
                unsigned int t = t0 + tr;
                if (t < batch && kc < k_tile) {
                    unsigned short hi, lo;
                    bf16_two(low[(size_t)t * lowrank + k0 + kc], &hi, &lo);
                    l_hi[tr][kc] = hi;
                    l_lo[tr][kc] = lo;
                } else {
                    l_hi[tr][kc] = 0u;
                    l_lo[tr][kc] = 0u;
                }
            }
            __syncthreads();

            for (unsigned int ks = 0u; ks < k_tile; ks += 16u) {
                unsigned int a0 = *reinterpret_cast<const unsigned int*>(&w_sh[m_base + group][ks + tin * 2u]);
                unsigned int a1 = *reinterpret_cast<const unsigned int*>(&w_sh[m_base + group + 8u][ks + tin * 2u]);
                unsigned int a2 = *reinterpret_cast<const unsigned int*>(&w_sh[m_base + group][ks + tin * 2u + 8u]);
                unsigned int a3 =
                    *reinterpret_cast<const unsigned int*>(&w_sh[m_base + group + 8u][ks + tin * 2u + 8u]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    unsigned int nb = n_base + (unsigned int)nt * 8u + group;
                    unsigned int b_hi0 = *reinterpret_cast<const unsigned int*>(&l_hi[nb][ks + tin * 2u]);
                    unsigned int b_hi1 = *reinterpret_cast<const unsigned int*>(&l_hi[nb][ks + tin * 2u + 8u]);
                    unsigned int b_lo0 = *reinterpret_cast<const unsigned int*>(&l_lo[nb][ks + tin * 2u]);
                    unsigned int b_lo1 = *reinterpret_cast<const unsigned int*>(&l_lo[nb][ks + tin * 2u + 8u]);
                    hc_mma_m16n8k16_bf16(dot[nt][0], dot[nt][1], dot[nt][2], dot[nt][3], a0, a1, a2, a3, b_hi0, b_hi1);
                    hc_mma_m16n8k16_bf16(dot[nt][0], dot[nt][1], dot[nt][2], dot[nt][3], a0, a1, a2, a3, b_lo0, b_lo1);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            unsigned int t_col0 = t0 + n_base + (unsigned int)nt * 8u + tin * 2u;
            unsigned int t_col1 = t_col0 + 1u;
            if (t_col0 < batch) {
                size_t nbase0 = ((size_t)t_col0 * hc + g) * hidden;
                if (i_row0 < hidden) {
                    float w0 = 1.0f / (1.0f + expf(-dot[nt][0]));
                    mean_acc[nt][0] += w0 * normed[nbase0 + i_row0];
                }
                if (i_row1 < hidden) {
                    float w2 = 1.0f / (1.0f + expf(-dot[nt][2]));
                    mean_acc[nt][2] += w2 * normed[nbase0 + i_row1];
                }
            }
            if (t_col1 < batch) {
                size_t nbase1 = ((size_t)t_col1 * hc + g) * hidden;
                if (i_row0 < hidden) {
                    float w1 = 1.0f / (1.0f + expf(-dot[nt][1]));
                    mean_acc[nt][1] += w1 * normed[nbase1 + i_row0];
                }
                if (i_row1 < hidden) {
                    float w3 = 1.0f / (1.0f + expf(-dot[nt][3]));
                    mean_acc[nt][3] += w3 * normed[nbase1 + i_row1];
                }
            }
        }
    }

    float denom = (float)hc;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        unsigned int t_col0 = t0 + n_base + (unsigned int)nt * 8u + tin * 2u;
        unsigned int t_col1 = t_col0 + 1u;
        if (t_col0 < batch) {
            size_t obase0 = (size_t)t_col0 * hidden;
            if (i_row0 < hidden) out[obase0 + i_row0] = mean_acc[nt][0] / denom;
            if (i_row1 < hidden) out[obase0 + i_row1] = mean_acc[nt][2] / denom;
        }
        if (t_col1 < batch) {
            size_t obase1 = (size_t)t_col1 * hidden;
            if (i_row0 < hidden) out[obase1 + i_row0] = mean_acc[nt][1] / denom;
            if (i_row1 < hidden) out[obase1 + i_row1] = mean_acc[nt][3] / denom;
        }
    }
}

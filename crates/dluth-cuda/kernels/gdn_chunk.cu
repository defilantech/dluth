// Chunked parallel WY Gated DeltaNet prefill (chunk size C = 64).
//
// For a chunk of 64 positions starting from state S_{-1}:
//   M[t][j] = beta[t] * exp(G[t] - G[j]) * (k[t] . k[j])   for j < t  (strictly lower triangular)
//   A = (I + M)^{-1}                                        (unit lower triangular, f32)
//   W[t]     = sum_{j<=t} A[t][j] * (beta[j] * exp(G[j])) * k[j]
//   U_raw[t] = sum_{j<=t} A[t][j] * beta[j] * v[j]
//   P[t][j]  = exp(G[t] - G[j]) * (q[t] . k[j])            for j <= t
//   Delta    = U_raw - W * S_{-1}
//   O[t]     = exp(G[t]) * (q[t] * S_{-1}) + sum_{j<=t} P[t][j] * Delta[j]
//   S_{C-1}  = exp(G[C-1]) * S_{-1} + sum_{j=0}^{C-1} (exp(G[C-1] - G[j]) * k[j]) * Delta[j]^T
//
// All cumulative log-decays G[t] <= 0 are accumulated in f32, so every expf argument is <= 0.
// CPU / sequential reference: `gdn_recurrent_step` and `dluth_kernels::gdn::step`.

#define GDN_WY_C 64
#define GDN_WY_WARPS 8
#define GDN_WY_ROWS 16
#define GDN_WY_COLS 4
#define GDN_WY_KMAX 128
#define GDN_WY_VMAX 128

// Stage 1: runs fully in parallel across (value_head, chunk).
// Grid: (heads_v, num_chunks, 1), block: (256, 1, 1).
extern "C" __global__ void gdn_chunk_prep(const float* mixed, const float* a, const float* b, const float* a_log,
                                          const float* dt_bias, float* qn_buf, float* kn_buf, float* g_buf,
                                          float* w_buf, float* u_buf, float* p_buf, unsigned int heads_k,
                                          unsigned int heads_v, unsigned int k_dim, unsigned int v_dim,
                                          unsigned int conv_dim) {
    __shared__ float mat[GDN_WY_C][GDN_WY_C];
    __shared__ float g_sh[GDN_WY_C];
    __shared__ float beta_sh[GDN_WY_C];

    unsigned int h = blockIdx.x;
    unsigned int c_idx = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid / 32;
    unsigned int lane = tid % 32;
    unsigned int key_width = heads_k * k_dim;
    unsigned int key_head = h / (heads_v / heads_k);
    size_t chunk_pos = (size_t)c_idx * GDN_WY_C;
    size_t slot = (size_t)c_idx * heads_v + h;

    float* qn = qn_buf + slot * GDN_WY_C * k_dim;
    float* kn = kn_buf + slot * GDN_WY_C * k_dim;
    float* g_out = g_buf + slot * GDN_WY_C;
    float* w_out = w_buf + slot * GDN_WY_C * k_dim;
    float* u_out = u_buf + slot * GDN_WY_C * v_dim;
    float* p_out = p_buf + slot * GDN_WY_C * GDN_WY_C;

    // 1. Normalize q and k per token and compute individual log-decays g_t and beta_t.
    float inv_sqrt_k = 1.0f / sqrtf((float)k_dim);
    float a_scale = expf(a_log[h]);
    float bias = dt_bias[h];
    for (unsigned int t = warp; t < GDN_WY_C; t += GDN_WY_WARPS) {
        const float* row = mixed + (chunk_pos + t) * conv_dim;
        float qs = 0.0f;
        float ks = 0.0f;
        for (unsigned int d = lane; d < k_dim; d += 32) {
            float qv = row[key_head * k_dim + d];
            float kv = row[key_width + key_head * k_dim + d];
            qs += qv * qv;
            ks += kv * kv;
        }
        for (int off = 16; off > 0; off >>= 1) {
            qs += __shfl_xor_sync(0xffffffffu, qs, off);
            ks += __shfl_xor_sync(0xffffffffu, ks, off);
        }
        float qscale = (1.0f / sqrtf(qs + 1e-6f)) * inv_sqrt_k;
        float kscale = 1.0f / sqrtf(ks + 1e-6f);
        for (unsigned int d = lane; d < k_dim; d += 32) {
            qn[(size_t)t * k_dim + d] = row[key_head * k_dim + d] * qscale;
            kn[(size_t)t * k_dim + d] = row[key_width + key_head * k_dim + d] * kscale;
        }
        if (lane == 0) {
            float gate = a[(chunk_pos + t) * heads_v + h] + bias;
            float sp = gate > 20.0f ? gate : logf(1.0f + expf(gate));
            g_sh[t] = -a_scale * sp;
            beta_sh[t] = 1.0f / (1.0f + expf(-b[(chunk_pos + t) * heads_v + h]));
        }
    }
    __syncthreads();

    // 2. Cumulative log-decay G[t] in f32.
    if (tid == 0) {
        for (unsigned int t = 1; t < GDN_WY_C; ++t) g_sh[t] += g_sh[t - 1];
    }
    __syncthreads();
    if (tid < GDN_WY_C) g_out[tid] = g_sh[tid];

    // 3. Strictly lower-triangular M[t][j] = beta[t] * exp(G[t] - G[j]) * (k[t] . k[j]).
    for (unsigned int idx = tid; idx < GDN_WY_C * GDN_WY_C; idx += blockDim.x) {
        unsigned int t = idx / GDN_WY_C;
        unsigned int j = idx % GDN_WY_C;
        if (j < t) {
            float dot = 0.0f;
            const float* kt = kn + (size_t)t * k_dim;
            const float* kj = kn + (size_t)j * k_dim;
            for (unsigned int d = 0; d < k_dim; ++d) dot += kt[d] * kj[d];
            mat[t][j] = beta_sh[t] * expf(g_sh[t] - g_sh[j]) * dot;
        } else {
            mat[t][j] = (t == j) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // 4. Invert (I + M) in place into A = (I + M)^{-1} in f32 by row-wise forward substitution.
    for (unsigned int t = 1; t < GDN_WY_C; ++t) {
        float val = 0.0f;
        if (tid < t) {
            unsigned int j = tid;
            float acc = 0.0f;
            for (unsigned int m = j; m < t; ++m) acc += mat[t][m] * mat[m][j];
            val = -acc;
        }
        __syncthreads();
        if (tid < t) mat[t][tid] = val;
        __syncthreads();
    }

    // 5. W = A * diag(beta * exp(G)) * K  and  U_raw = A * diag(beta) * V.
    for (unsigned int idx = tid; idx < GDN_WY_C * k_dim; idx += blockDim.x) {
        unsigned int t = idx / k_dim;
        unsigned int d = idx % k_dim;
        float acc = 0.0f;
        for (unsigned int j = 0; j <= t; ++j)
            acc += mat[t][j] * (beta_sh[j] * expf(g_sh[j])) * kn[(size_t)j * k_dim + d];
        w_out[idx] = acc;
    }
    for (unsigned int idx = tid; idx < GDN_WY_C * v_dim; idx += blockDim.x) {
        unsigned int t = idx / v_dim;
        unsigned int d = idx % v_dim;
        float acc = 0.0f;
        for (unsigned int j = 0; j <= t; ++j) {
            float vj = mixed[(chunk_pos + j) * conv_dim + 2 * key_width + h * v_dim + d];
            acc += mat[t][j] * beta_sh[j] * vj;
        }
        u_out[idx] = acc;
    }

    // 6. Lower-triangular intra-chunk query-key matrix P[t][j] = exp(G[t] - G[j]) * (q[t] . k[j]).
    for (unsigned int idx = tid; idx < GDN_WY_C * GDN_WY_C; idx += blockDim.x) {
        unsigned int t = idx / GDN_WY_C;
        unsigned int j = idx % GDN_WY_C;
        if (j <= t) {
            float dot = 0.0f;
            const float* qt = qn + (size_t)t * k_dim;
            const float* kj = kn + (size_t)j * k_dim;
            for (unsigned int d = 0; d < k_dim; ++d) dot += qt[d] * kj[d];
            p_out[idx] = expf(g_sh[t] - g_sh[j]) * dot;
        } else {
            p_out[idx] = 0.0f;
        }
    }
}

// Stage 2: propagates the f32 state S[k_dim][v_dim] in registers across all chunks of a sweep
// and writes the chunk outputs. Static shared memory: 41.25 KB (< 48 KB).
// Grid: (heads_v, 1, 1), block: (256, 1, 1).
extern "C" __global__ void gdn_chunk_state_and_out(const float* qn_buf, const float* kn_buf, const float* g_buf,
                                                   const float* w_buf, const float* u_buf, const float* p_buf,
                                                   float* state, float* out, unsigned int heads_v, unsigned int k_dim,
                                                   unsigned int v_dim, unsigned int num_chunks) {
    __shared__ float delta_sh[GDN_WY_C][GDN_WY_VMAX];
    __shared__ float part[GDN_WY_WARPS][2][GDN_WY_VMAX];
    __shared__ float row_k[2][GDN_WY_KMAX];
    __shared__ float g_sh[GDN_WY_C];

    unsigned int h = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid / 32;
    unsigned int lane = tid % 32;
    unsigned int value_dim = heads_v * v_dim;
    float* base = state + (size_t)h * k_dim * v_dim;

    float s[GDN_WY_ROWS][GDN_WY_COLS];
#pragma unroll
    for (int r = 0; r < GDN_WY_ROWS; ++r) {
        unsigned int kk = warp * GDN_WY_ROWS + r;
#pragma unroll
        for (int c = 0; c < GDN_WY_COLS; ++c) {
            unsigned int dv = lane + 32 * c;
            s[r][c] = (kk < k_dim && dv < v_dim) ? base[(size_t)kk * v_dim + dv] : 0.0f;
        }
    }

    for (unsigned int c_idx = 0; c_idx < num_chunks; ++c_idx) {
        size_t slot = (size_t)c_idx * heads_v + h;
        const float* qn = qn_buf + slot * GDN_WY_C * k_dim;
        const float* kn = kn_buf + slot * GDN_WY_C * k_dim;
        const float* g_in = g_buf + slot * GDN_WY_C;
        const float* w_in = w_buf + slot * GDN_WY_C * k_dim;
        const float* u_in = u_buf + slot * GDN_WY_C * v_dim;
        const float* p_in = p_buf + slot * GDN_WY_C * GDN_WY_C;

        if (tid < GDN_WY_C) g_sh[tid] = g_in[tid];
        __syncthreads();

        // 2a. Delta = U_raw - W * S_{-1} (2 tokens per iteration).
        for (unsigned int t0 = 0; t0 < GDN_WY_C; t0 += 2) {
            if (tid < k_dim) {
                row_k[0][tid] = w_in[(size_t)t0 * k_dim + tid];
                row_k[1][tid] = w_in[(size_t)(t0 + 1) * k_dim + tid];
            }
            __syncthreads();

            float acc0[GDN_WY_COLS];
            float acc1[GDN_WY_COLS];
#pragma unroll
            for (int c = 0; c < GDN_WY_COLS; ++c) {
                acc0[c] = 0.0f;
                acc1[c] = 0.0f;
            }
#pragma unroll
            for (int r = 0; r < GDN_WY_ROWS; ++r) {
                unsigned int kk = warp * GDN_WY_ROWS + r;
                if (kk < k_dim) {
                    float w0 = row_k[0][kk];
                    float w1 = row_k[1][kk];
#pragma unroll
                    for (int c = 0; c < GDN_WY_COLS; ++c) {
                        acc0[c] += w0 * s[r][c];
                        acc1[c] += w1 * s[r][c];
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < GDN_WY_COLS; ++c) {
                unsigned int dv = lane + 32 * c;
                if (dv < v_dim) {
                    part[warp][0][dv] = acc0[c];
                    part[warp][1][dv] = acc1[c];
                }
            }
            __syncthreads();
            if (tid < 2 * v_dim) {
                unsigned int u = tid / v_dim;
                unsigned int dv = tid % v_dim;
                float total = 0.0f;
                for (unsigned int w = 0; w < GDN_WY_WARPS; ++w) total += part[w][u][dv];
                delta_sh[t0 + u][dv] = u_in[(size_t)(t0 + u) * v_dim + dv] - total;
            }
            __syncthreads();
        }

        // 2b. O[t] = exp(G[t]) * (Q[t] * S_{-1}) + sum_{j<=t} P[t][j] * Delta[j].
        size_t chunk_pos = (size_t)c_idx * GDN_WY_C;
        for (unsigned int t0 = 0; t0 < GDN_WY_C; t0 += 2) {
            if (tid < k_dim) {
                row_k[0][tid] = qn[(size_t)t0 * k_dim + tid];
                row_k[1][tid] = qn[(size_t)(t0 + 1) * k_dim + tid];
            }
            __syncthreads();

            float acc0[GDN_WY_COLS];
            float acc1[GDN_WY_COLS];
#pragma unroll
            for (int c = 0; c < GDN_WY_COLS; ++c) {
                acc0[c] = 0.0f;
                acc1[c] = 0.0f;
            }
#pragma unroll
            for (int r = 0; r < GDN_WY_ROWS; ++r) {
                unsigned int kk = warp * GDN_WY_ROWS + r;
                if (kk < k_dim) {
                    float q0 = row_k[0][kk];
                    float q1 = row_k[1][kk];
#pragma unroll
                    for (int c = 0; c < GDN_WY_COLS; ++c) {
                        acc0[c] += q0 * s[r][c];
                        acc1[c] += q1 * s[r][c];
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < GDN_WY_COLS; ++c) {
                unsigned int dv = lane + 32 * c;
                if (dv < v_dim) {
                    part[warp][0][dv] = acc0[c];
                    part[warp][1][dv] = acc1[c];
                }
            }
            __syncthreads();
            if (tid < 2 * v_dim) {
                unsigned int u = tid / v_dim;
                unsigned int dv = tid % v_dim;
                unsigned int t = t0 + u;
                float inter = 0.0f;
                for (unsigned int w = 0; w < GDN_WY_WARPS; ++w) inter += part[w][u][dv];
                inter *= expf(g_sh[t]);
                float intra = 0.0f;
                const float* pt = p_in + (size_t)t * GDN_WY_C;
                for (unsigned int j = 0; j <= t; ++j) intra += pt[j] * delta_sh[j][dv];
                out[(chunk_pos + t) * value_dim + h * v_dim + dv] = inter + intra;
            }
            __syncthreads();
        }

        // 2c. State update: S_{C-1} = exp(G[C-1]) * S_{-1} + K_scaled^T * Delta.
        float chunk_decay = expf(g_sh[GDN_WY_C - 1]);
#pragma unroll
        for (int r = 0; r < GDN_WY_ROWS; ++r) {
#pragma unroll
            for (int c = 0; c < GDN_WY_COLS; ++c) s[r][c] *= chunk_decay;
        }
        float g_last = g_sh[GDN_WY_C - 1];
        for (unsigned int j0 = 0; j0 < GDN_WY_C; j0 += 2) {
            if (tid < k_dim) {
                row_k[0][tid] = kn[(size_t)j0 * k_dim + tid] * expf(g_last - g_sh[j0]);
                row_k[1][tid] = kn[(size_t)(j0 + 1) * k_dim + tid] * expf(g_last - g_sh[j0 + 1]);
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < GDN_WY_ROWS; ++r) {
                unsigned int kk = warp * GDN_WY_ROWS + r;
                if (kk < k_dim) {
                    float k0 = row_k[0][kk];
                    float k1 = row_k[1][kk];
#pragma unroll
                    for (int c = 0; c < GDN_WY_COLS; ++c) {
                        unsigned int dv = lane + 32 * c;
                        if (dv < v_dim) {
                            s[r][c] += k0 * delta_sh[j0][dv] + k1 * delta_sh[j0 + 1][dv];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < GDN_WY_ROWS; ++r) {
        unsigned int kk = warp * GDN_WY_ROWS + r;
#pragma unroll
        for (int c = 0; c < GDN_WY_COLS; ++c) {
            unsigned int dv = lane + 32 * c;
            if (kk < k_dim && dv < v_dim) base[(size_t)kk * v_dim + dv] = s[r][c];
        }
    }
}

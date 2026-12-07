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
#define GDN_WY_VTILE 32
#define GDN_WY_STEP 8
#define GDN_WY_KMAX 128

// Stage 1: runs fully in parallel across (value_head, chunk).
// Grid: (heads_v, num_chunks, 1), block: (256, 1, 1).
extern "C" __global__ void gdn_chunk_prep(const float* mixed, const float* a, const float* b, const float* a_log,
                                          const float* dt_bias, float* qn_buf, float* kn_buf, float* g_buf,
                                          float* w_buf, float* u_buf, float* p_buf, unsigned int heads_k,
                                          unsigned int heads_v, unsigned int k_dim, unsigned int v_dim,
                                          unsigned int conv_dim) {
    __shared__ float mat[GDN_WY_C][GDN_WY_C];
    // +1 stride avoids 32-way shared-memory bank conflicts when adjacent lanes read down a column.
    __shared__ float tile[GDN_WY_C][65];
    __shared__ float g_sh[GDN_WY_C];
    __shared__ float beta_sh[GDN_WY_C];
    __shared__ float beta_exp_g[GDN_WY_C];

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
    if (tid < GDN_WY_C) {
        g_out[tid] = g_sh[tid];
        beta_exp_g[tid] = beta_sh[tid] * expf(g_sh[tid]);
    }

    // 3. Strictly lower-triangular M[t][j] = beta[t] * exp(G[t] - G[j]) * (k[t] . k[j]).
    float dot_acc[16];
#pragma unroll
    for (int iter = 0; iter < 16; ++iter) dot_acc[iter] = 0.0f;
    for (unsigned int d0 = 0; d0 < k_dim; d0 += 64u) {
        unsigned int d_tile = (k_dim - d0 < 64u) ? (k_dim - d0) : 64u;
        for (unsigned int idx = tid; idx < GDN_WY_C * d_tile; idx += 256u) {
            unsigned int row = idx / d_tile;
            unsigned int col = idx % d_tile;
            tile[row][col] = kn[(size_t)row * k_dim + d0 + col];
        }
        __syncthreads();
#pragma unroll
        for (int iter = 0; iter < 16; ++iter) {
            unsigned int idx = tid + (unsigned int)iter * 256u;
            unsigned int t = idx >> 6;
            unsigned int j = idx & 63u;
            if (j < t) {
                float s = dot_acc[iter];
#pragma unroll 8
                for (unsigned int d = 0; d < d_tile; ++d) s += tile[t][d] * tile[j][d];
                dot_acc[iter] = s;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
        unsigned int idx = tid + (unsigned int)iter * 256u;
        unsigned int t = idx >> 6;
        unsigned int j = idx & 63u;
        if (j < t) {
            mat[t][j] = beta_sh[t] * expf(g_sh[t] - g_sh[j]) * dot_acc[iter];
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
    for (unsigned int d0 = 0; d0 < k_dim; d0 += 64u) {
        unsigned int d_tile = (k_dim - d0 < 64u) ? (k_dim - d0) : 64u;
        for (unsigned int idx = tid; idx < GDN_WY_C * d_tile; idx += 256u) {
            unsigned int j = idx / d_tile;
            unsigned int col = idx % d_tile;
            tile[j][col] = beta_exp_g[j] * kn[(size_t)j * k_dim + d0 + col];
        }
        __syncthreads();
        for (unsigned int idx = tid; idx < GDN_WY_C * d_tile; idx += 256u) {
            unsigned int t = idx / d_tile;
            unsigned int col = idx % d_tile;
            float acc = 0.0f;
            for (unsigned int j = 0; j <= t; ++j) acc += mat[t][j] * tile[j][col];
            w_out[(size_t)t * k_dim + d0 + col] = acc;
        }
        __syncthreads();
    }
    for (unsigned int d0 = 0; d0 < v_dim; d0 += 64u) {
        unsigned int d_tile = (v_dim - d0 < 64u) ? (v_dim - d0) : 64u;
        for (unsigned int idx = tid; idx < GDN_WY_C * d_tile; idx += 256u) {
            unsigned int j = idx / d_tile;
            unsigned int col = idx % d_tile;
            float vj = mixed[(chunk_pos + j) * conv_dim + 2 * key_width + h * v_dim + d0 + col];
            tile[j][col] = beta_sh[j] * vj;
        }
        __syncthreads();
        for (unsigned int idx = tid; idx < GDN_WY_C * d_tile; idx += 256u) {
            unsigned int t = idx / d_tile;
            unsigned int col = idx % d_tile;
            float acc = 0.0f;
            for (unsigned int j = 0; j <= t; ++j) acc += mat[t][j] * tile[j][col];
            u_out[(size_t)t * v_dim + d0 + col] = acc;
        }
        __syncthreads();
    }

    // 6. Lower-triangular intra-chunk query-key matrix P[t][j] = exp(G[t] - G[j]) * (q[t] . k[j]).
    // `mat` is no longer needed and is reused as the shared tile for `qn`.
#pragma unroll
    for (int iter = 0; iter < 16; ++iter) dot_acc[iter] = 0.0f;
    for (unsigned int d0 = 0; d0 < k_dim; d0 += 64u) {
        unsigned int d_tile = (k_dim - d0 < 64u) ? (k_dim - d0) : 64u;
        for (unsigned int idx = tid; idx < GDN_WY_C * d_tile; idx += 256u) {
            unsigned int row = idx / d_tile;
            unsigned int col = idx % d_tile;
            mat[row][col] = qn[(size_t)row * k_dim + d0 + col];
            tile[row][col] = kn[(size_t)row * k_dim + d0 + col];
        }
        __syncthreads();
#pragma unroll
        for (int iter = 0; iter < 16; ++iter) {
            unsigned int idx = tid + (unsigned int)iter * 256u;
            unsigned int t = idx >> 6;
            unsigned int j = idx & 63u;
            if (j <= t) {
                float s = dot_acc[iter];
#pragma unroll 8
                for (unsigned int d = 0; d < d_tile; ++d) s += mat[t][d] * tile[j][d];
                dot_acc[iter] = s;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
        unsigned int idx = tid + (unsigned int)iter * 256u;
        unsigned int t = idx >> 6;
        unsigned int j = idx & 63u;
        p_out[idx] = (j <= t) ? expf(g_sh[t] - g_sh[j]) * dot_acc[iter] : 0.0f;
    }
}

// Stage 2: propagates one 32-column tile of the f32 state S[k_dim][v_dim] in registers across
// all chunks of a sweep and writes the chunk outputs. Splitting v_dim across 32-column tiles
// keeps register pressure low (16 state floats/thread) and exposes 4x more blocks to the SMs.
// Static shared memory: 22.5 KB (< 48 KB).
// Grid: (heads_v, ceil(v_dim / 32), 1), block: (256, 1, 1).
extern "C" __global__ void gdn_chunk_state_and_out(const float* qn_buf, const float* kn_buf, const float* g_buf,
                                                   const float* w_buf, const float* u_buf, const float* p_buf,
                                                   float* state, float* out, unsigned int heads_v, unsigned int k_dim,
                                                   unsigned int v_dim, unsigned int num_chunks) {
    __shared__ float delta_sh[GDN_WY_C][GDN_WY_VTILE];
    __shared__ float part[GDN_WY_WARPS][GDN_WY_STEP][GDN_WY_VTILE];
    __shared__ float row_k[GDN_WY_STEP][GDN_WY_KMAX];
    __shared__ float p_sh[GDN_WY_STEP][GDN_WY_C];
    __shared__ float g_sh[GDN_WY_C];
    __shared__ float exp_g_sh[GDN_WY_C];

    unsigned int h = blockIdx.x;
    unsigned int dv_base = blockIdx.y * GDN_WY_VTILE;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid / 32;
    unsigned int lane = tid % 32;
    unsigned int dv = dv_base + lane;
    unsigned int value_dim = heads_v * v_dim;
    float* base = state + (size_t)h * k_dim * v_dim;

    float s[GDN_WY_ROWS];
#pragma unroll
    for (int r = 0; r < GDN_WY_ROWS; ++r) {
        unsigned int kk = warp * GDN_WY_ROWS + r;
        s[r] = (kk < k_dim && dv < v_dim) ? base[(size_t)kk * v_dim + dv] : 0.0f;
    }

    for (unsigned int c_idx = 0; c_idx < num_chunks; ++c_idx) {
        size_t slot = (size_t)c_idx * heads_v + h;
        const float* qn = qn_buf + slot * GDN_WY_C * k_dim;
        const float* kn = kn_buf + slot * GDN_WY_C * k_dim;
        const float* g_in = g_buf + slot * GDN_WY_C;
        const float* w_in = w_buf + slot * GDN_WY_C * k_dim;
        const float* u_in = u_buf + slot * GDN_WY_C * v_dim;
        const float* p_in = p_buf + slot * GDN_WY_C * GDN_WY_C;

        if (tid < GDN_WY_C) {
            float gv = g_in[tid];
            g_sh[tid] = gv;
            exp_g_sh[tid] = expf(gv);
        }
        __syncthreads();

        // 2a. Delta = U_raw - W * S_{-1} (8 tokens per iteration).
        for (unsigned int t0 = 0; t0 < GDN_WY_C; t0 += GDN_WY_STEP) {
            for (unsigned int idx = tid; idx < GDN_WY_STEP * k_dim; idx += 256u) {
                unsigned int u = idx / k_dim;
                unsigned int k = idx % k_dim;
                row_k[u][k] = w_in[(size_t)(t0 + u) * k_dim + k];
            }
            __syncthreads();

            float acc[GDN_WY_STEP];
#pragma unroll
            for (int u = 0; u < GDN_WY_STEP; ++u) acc[u] = 0.0f;
#pragma unroll
            for (int r = 0; r < GDN_WY_ROWS; ++r) {
                unsigned int kk = warp * GDN_WY_ROWS + r;
                if (kk < k_dim) {
                    float sr = s[r];
#pragma unroll
                    for (int u = 0; u < GDN_WY_STEP; ++u) acc[u] += row_k[u][kk] * sr;
                }
            }
#pragma unroll
            for (int u = 0; u < GDN_WY_STEP; ++u) part[warp][u][lane] = acc[u];
            __syncthreads();

            if (dv < v_dim) {
                float total = 0.0f;
#pragma unroll
                for (unsigned int w = 0; w < GDN_WY_WARPS; ++w) total += part[w][warp][lane];
                delta_sh[t0 + warp][lane] = u_in[(size_t)(t0 + warp) * v_dim + dv] - total;
            }
            __syncthreads();
        }

        // 2b. O[t] = exp(G[t]) * (Q[t] * S_{-1}) + sum_{j<=t} P[t][j] * Delta[j].
        size_t chunk_pos = (size_t)c_idx * GDN_WY_C;
        for (unsigned int t0 = 0; t0 < GDN_WY_C; t0 += GDN_WY_STEP) {
            for (unsigned int idx = tid; idx < GDN_WY_STEP * k_dim; idx += 256u) {
                unsigned int u = idx / k_dim;
                unsigned int k = idx % k_dim;
                row_k[u][k] = qn[(size_t)(t0 + u) * k_dim + k];
            }
            for (unsigned int idx = tid; idx < GDN_WY_STEP * GDN_WY_C; idx += 256u) {
                unsigned int u = idx >> 6;
                unsigned int j = idx & 63u;
                p_sh[u][j] = p_in[(size_t)(t0 + u) * GDN_WY_C + j];
            }
            __syncthreads();

            float acc[GDN_WY_STEP];
#pragma unroll
            for (int u = 0; u < GDN_WY_STEP; ++u) acc[u] = 0.0f;
#pragma unroll
            for (int r = 0; r < GDN_WY_ROWS; ++r) {
                unsigned int kk = warp * GDN_WY_ROWS + r;
                if (kk < k_dim) {
                    float sr = s[r];
#pragma unroll
                    for (int u = 0; u < GDN_WY_STEP; ++u) acc[u] += row_k[u][kk] * sr;
                }
            }
#pragma unroll
            for (int u = 0; u < GDN_WY_STEP; ++u) part[warp][u][lane] = acc[u];
            __syncthreads();

            if (dv < v_dim) {
                unsigned int t = t0 + warp;
                float inter = 0.0f;
#pragma unroll
                for (unsigned int w = 0; w < GDN_WY_WARPS; ++w) inter += part[w][warp][lane];
                inter *= exp_g_sh[t];
                float intra = 0.0f;
                for (unsigned int j = 0; j <= t; ++j) intra += p_sh[warp][j] * delta_sh[j][lane];
                out[(chunk_pos + t) * value_dim + h * v_dim + dv] = inter + intra;
            }
            __syncthreads();
        }

        // 2c. State update: S_{C-1} = exp(G[C-1]) * S_{-1} + K_scaled^T * Delta.
        float chunk_decay = expf(g_sh[GDN_WY_C - 1]);
#pragma unroll
        for (int r = 0; r < GDN_WY_ROWS; ++r) s[r] *= chunk_decay;
        float g_last = g_sh[GDN_WY_C - 1];
        if (tid < GDN_WY_C) exp_g_sh[tid] = expf(g_last - g_sh[tid]);
        __syncthreads();

        for (unsigned int j0 = 0; j0 < GDN_WY_C; j0 += GDN_WY_STEP) {
            for (unsigned int idx = tid; idx < GDN_WY_STEP * k_dim; idx += 256u) {
                unsigned int u = idx / k_dim;
                unsigned int k = idx % k_dim;
                row_k[u][k] = kn[(size_t)(j0 + u) * k_dim + k] * exp_g_sh[j0 + u];
            }
            __syncthreads();

            float d_reg[GDN_WY_STEP];
#pragma unroll
            for (int u = 0; u < GDN_WY_STEP; ++u) {
                d_reg[u] = (dv < v_dim) ? delta_sh[j0 + u][lane] : 0.0f;
            }
#pragma unroll
            for (int r = 0; r < GDN_WY_ROWS; ++r) {
                unsigned int kk = warp * GDN_WY_ROWS + r;
                if (kk < k_dim) {
                    float sr = s[r];
#pragma unroll
                    for (int u = 0; u < GDN_WY_STEP; ++u) sr += row_k[u][kk] * d_reg[u];
                    s[r] = sr;
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < GDN_WY_ROWS; ++r) {
        unsigned int kk = warp * GDN_WY_ROWS + r;
        if (kk < k_dim && dv < v_dim) base[(size_t)kk * v_dim + dv] = s[r];
    }
}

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

// --- Blackwell / Ampere+ TF32 tensor-core chunked WY Gated DeltaNet prefill ---

__device__ __forceinline__ unsigned int gdn_f32_to_tf32(float x) {
    unsigned int r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void gdn_mma_tf32_m16n8k8(float& d0, float& d1, float& d2, float& d3, unsigned int a0,
                                                     unsigned int a1, unsigned int a2, unsigned int a3,
                                                     unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

union GdnPrepMat {
    float f[GDN_WY_C][68];
    unsigned int u[GDN_WY_C][68];
};

union GdnPrepTile {
    float f[GDN_WY_C][68];
    unsigned int u_row[GDN_WY_C][68];
    unsigned int u_col[GDN_WY_C][72];
};

// Stage 1 (TF32 tensor-core fast path): runs in parallel across `(value_head, chunk)`.
// Keeps cumulative log-decay `G[t]` and blocked Schur triangular inversion `A = (I + M)^{-1}`
// in full f32 while running `K @ K^T`, `A @ K_scaled`, `A @ V_scaled`, and `Q @ K^T` on TF32
// tensor cores (`mma.sync.aligned.m16n8k8`) with bank-conflict-free shared-memory strides.
// Requires `k_dim % 16 == 0`, `v_dim % 16 == 0`, `k_dim <= 128`, `v_dim <= 128`.
// Grid: (heads_v, num_chunks, 1), block: (256, 1, 1). Static smem: ~36.5 KB.
extern "C" __global__ void gdn_chunk_prep_tc(const float* mixed, const float* a, const float* b, const float* a_log,
                                             const float* dt_bias, float* qn_buf, float* kn_buf, float* g_buf,
                                             float* w_buf, float* u_buf, float* p_buf, unsigned int heads_k,
                                             unsigned int heads_v, unsigned int k_dim, unsigned int v_dim,
                                             unsigned int conv_dim) {
    __shared__ GdnPrepMat mat;
    __shared__ GdnPrepTile tile;
    __shared__ float g_sh[GDN_WY_C];
    __shared__ float beta_sh[GDN_WY_C];
    __shared__ float beta_exp_g[GDN_WY_C];

    unsigned int h = blockIdx.x;
    unsigned int c_idx = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int lt = lane & 3u;
    unsigned int warp_m = warp >> 1;
    unsigned int warp_n = warp & 1u;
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
        for (unsigned int d = lane; d < k_dim; d += 32u) {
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
        for (unsigned int d = lane; d < k_dim; d += 32u) {
            qn[(size_t)t * k_dim + d] = row[key_head * k_dim + d] * qscale;
            kn[(size_t)t * k_dim + d] = row[key_width + key_head * k_dim + d] * kscale;
        }
        if (lane == 0u) {
            float gate = a[(chunk_pos + t) * heads_v + h] + bias;
            float sp = gate > 20.0f ? gate : logf(1.0f + expf(gate));
            g_sh[t] = -a_scale * sp;
            beta_sh[t] = 1.0f / (1.0f + expf(-b[(chunk_pos + t) * heads_v + h]));
        }
    }
    __syncthreads();

    // 2. Cumulative log-decay G[t] in f32.
    if (tid == 0u) {
        for (unsigned int t = 1u; t < GDN_WY_C; ++t) g_sh[t] += g_sh[t - 1u];
    }
    __syncthreads();
    if (tid < GDN_WY_C) {
        g_out[tid] = g_sh[tid];
        beta_exp_g[tid] = beta_sh[tid] * expf(g_sh[tid]);
    }

    // 3. Strictly lower-triangular M[t][j] = beta[t] * exp(G[t] - G[j]) * (k[t] . k[j]) via TF32 MMA.
    unsigned int m0 = warp_m * 16u;
    unsigned int n0 = warp_n * 32u;
    float acc[4][4];
#pragma unroll
    for (int vn = 0; vn < 4; ++vn) {
        acc[vn][0] = 0.0f; acc[vn][1] = 0.0f; acc[vn][2] = 0.0f; acc[vn][3] = 0.0f;
    }
    for (unsigned int d0 = 0u; d0 < k_dim; d0 += 64u) {
        unsigned int d_tile = (k_dim - d0 < 64u) ? (k_dim - d0) : 64u;
        unsigned int d_vecs = d_tile >> 2;
        for (unsigned int idx = tid; idx < GDN_WY_C * d_vecs; idx += 256u) {
            unsigned int row = idx / d_vecs;
            unsigned int cv = (idx % d_vecs) << 2;
            float4 v = *reinterpret_cast<const float4*>(kn + (size_t)row * k_dim + d0 + cv);
            tile.u_row[row][cv] = gdn_f32_to_tf32(v.x);
            tile.u_row[row][cv + 1u] = gdn_f32_to_tf32(v.y);
            tile.u_row[row][cv + 2u] = gdn_f32_to_tf32(v.z);
            tile.u_row[row][cv + 3u] = gdn_f32_to_tf32(v.w);
        }
        __syncthreads();

        for (unsigned int kk = 0u; kk < d_tile; kk += 8u) {
            unsigned int a0 = tile.u_row[m0 + g][kk + lt];
            unsigned int a1 = tile.u_row[m0 + g + 8u][kk + lt];
            unsigned int a2 = tile.u_row[m0 + g][kk + lt + 4u];
            unsigned int a3 = tile.u_row[m0 + g + 8u][kk + lt + 4u];
#pragma unroll
            for (unsigned int vn = 0u; vn < 4u; ++vn) {
                unsigned int col_base = n0 + vn * 8u;
                if (col_base < m0 + 16u) {
                    unsigned int b0 = tile.u_row[col_base + g][kk + lt];
                    unsigned int b1 = tile.u_row[col_base + g][kk + lt + 4u];
                    gdn_mma_tf32_m16n8k8(acc[vn][0], acc[vn][1], acc[vn][2], acc[vn][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    unsigned int r0 = m0 + g;
    unsigned int r1 = r0 + 8u;
    float b_r0 = beta_sh[r0], b_r1 = beta_sh[r1];
    float g_r0 = g_sh[r0], g_r1 = g_sh[r1];
#pragma unroll
    for (unsigned int vn = 0u; vn < 4u; ++vn) {
        unsigned int c0 = n0 + vn * 8u + lt * 2u;
        unsigned int c1 = c0 + 1u;
        mat.f[r0][c0] = (c0 < r0) ? (b_r0 * expf(g_r0 - g_sh[c0]) * acc[vn][0]) : ((c0 == r0) ? 1.0f : 0.0f);
        mat.f[r0][c1] = (c1 < r0) ? (b_r0 * expf(g_r0 - g_sh[c1]) * acc[vn][1]) : ((c1 == r0) ? 1.0f : 0.0f);
        mat.f[r1][c0] = (c0 < r1) ? (b_r1 * expf(g_r1 - g_sh[c0]) * acc[vn][2]) : ((c0 == r1) ? 1.0f : 0.0f);
        mat.f[r1][c1] = (c1 < r1) ? (b_r1 * expf(g_r1 - g_sh[c1]) * acc[vn][3]) : ((c1 == r1) ? 1.0f : 0.0f);
    }
    __syncthreads();

    // 4. Invert (I + M) in place into A = (I + M)^{-1} in full f32 via 3-level blocked Schur
    //    inversion (5 __syncthreads() instead of 126).
    // 4a. Invert four 16x16 diagonal blocks in parallel across warps 0..3.
    if (warp < 4u) {
        unsigned int base = warp * 16u;
        for (unsigned int r = 1u; r < 16u; ++r) {
            float val = 0.0f;
            if (lane < r) {
                float s = 0.0f;
                for (unsigned int m = lane; m < r; ++m) {
                    s += mat.f[base + r][base + m] * mat.f[base + m][base + lane];
                }
                val = -s;
            }
            __syncwarp();
            if (lane < r) mat.f[base + r][base + lane] = val;
            __syncwarp();
        }
    }
    __syncthreads();

    // 4b. Merge into two 32x32 inverses: A10 = -(A11 @ L10) @ A00 and A32 = -(A33 @ L32) @ A22.
    {
        unsigned int blk = tid >> 7;        // 0 -> (16..31, 0..15), 1 -> (48..63, 32..47)
        unsigned int local = tid & 127u;    // 128 threads cover 256 elements (2 each)
        unsigned int r_off = blk * 32u + 16u;
        unsigned int c_off = blk * 32u;
        for (unsigned int pass = 0u; pass < 2u; ++pass) {
            unsigned int idx = local + pass * 128u;
            unsigned int r = idx >> 4;
            unsigned int c = idx & 15u;
            float s = 0.0f;
            for (unsigned int m = 0u; m <= r; ++m) {
                s += mat.f[r_off + r][r_off + m] * mat.f[r_off + m][c_off + c];
            }
            tile.f[r_off + r][c_off + c] = s;
        }
        __syncthreads();
        for (unsigned int pass = 0u; pass < 2u; ++pass) {
            unsigned int idx = local + pass * 128u;
            unsigned int r = idx >> 4;
            unsigned int c = idx & 15u;
            float s = 0.0f;
            for (unsigned int m = c; m < 16u; ++m) {
                s += tile.f[r_off + r][c_off + m] * mat.f[c_off + m][c_off + c];
            }
            mat.f[r_off + r][c_off + c] = -s;
        }
    }
    __syncthreads();

    // 4c. Merge into the full 64x64 inverse: A_bl = -(A_bot @ L_bl) @ A_top (32x32 block).
    for (unsigned int idx = tid; idx < 1024u; idx += 256u) {
        unsigned int r = idx >> 5;
        unsigned int c = idx & 31u;
        float s = 0.0f;
        for (unsigned int m = 0u; m <= r; ++m) {
            s += mat.f[32u + r][32u + m] * mat.f[32u + m][c];
        }
        tile.f[r][c] = s;
    }
    __syncthreads();
    for (unsigned int idx = tid; idx < 1024u; idx += 256u) {
        unsigned int r = idx >> 5;
        unsigned int c = idx & 31u;
        float s = 0.0f;
        for (unsigned int m = c; m < 32u; ++m) {
            s += tile.f[r][m] * mat.f[m][c];
        }
        mat.f[32u + r][c] = -s;
    }
    __syncthreads();

    // Convert A in place to TF32 for `W = A @ K_scaled` and `U = A @ V_scaled`.
    for (unsigned int idx = tid; idx < GDN_WY_C * GDN_WY_C; idx += 256u) {
        unsigned int r = idx >> 6;
        unsigned int c = idx & 63u;
        mat.u[r][c] = gdn_f32_to_tf32(mat.f[r][c]);
    }
    __syncthreads();

    // 5a. W = A * diag(beta * exp(G)) * K via TF32 MMA with coalesced float4 loads and stores.
    for (unsigned int d0 = 0u; d0 < k_dim; d0 += 64u) {
        unsigned int d_tile = (k_dim - d0 < 64u) ? (k_dim - d0) : 64u;
        unsigned int d_vecs = d_tile >> 2;
        for (unsigned int idx = tid; idx < GDN_WY_C * d_vecs; idx += 256u) {
            unsigned int j = idx / d_vecs;
            unsigned int cv = (idx % d_vecs) << 2;
            float sc = beta_exp_g[j];
            float4 v = *reinterpret_cast<const float4*>(kn + (size_t)j * k_dim + d0 + cv);
            tile.u_col[j][cv] = gdn_f32_to_tf32(sc * v.x);
            tile.u_col[j][cv + 1u] = gdn_f32_to_tf32(sc * v.y);
            tile.u_col[j][cv + 2u] = gdn_f32_to_tf32(sc * v.z);
            tile.u_col[j][cv + 3u] = gdn_f32_to_tf32(sc * v.w);
        }
        __syncthreads();

        float w_acc[4][4];
        if (n0 < d_tile) {
#pragma unroll
            for (int vn = 0; vn < 4; ++vn) {
                w_acc[vn][0] = 0.0f; w_acc[vn][1] = 0.0f; w_acc[vn][2] = 0.0f; w_acc[vn][3] = 0.0f;
            }
            for (unsigned int kk = 0u; kk < m0 + 16u; kk += 8u) {
                unsigned int a0 = mat.u[m0 + g][kk + lt];
                unsigned int a1 = mat.u[m0 + g + 8u][kk + lt];
                unsigned int a2 = mat.u[m0 + g][kk + lt + 4u];
                unsigned int a3 = mat.u[m0 + g + 8u][kk + lt + 4u];
#pragma unroll
                for (unsigned int vn = 0u; vn < 4u; ++vn) {
                    unsigned int col_base = n0 + vn * 8u;
                    if (col_base < d_tile) {
                        unsigned int b0 = tile.u_col[kk + lt][col_base + g];
                        unsigned int b1 = tile.u_col[kk + lt + 4u][col_base + g];
                        gdn_mma_tf32_m16n8k8(w_acc[vn][0], w_acc[vn][1], w_acc[vn][2], w_acc[vn][3], a0, a1, a2, a3,
                                             b0, b1);
                    }
                }
            }
        }
        __syncthreads();
        if (n0 < d_tile) {
#pragma unroll
            for (unsigned int vn = 0u; vn < 4u; ++vn) {
                unsigned int col_base = n0 + vn * 8u;
                if (col_base < d_tile) {
                    unsigned int c0 = col_base + lt * 2u;
                    tile.f[r0][c0] = w_acc[vn][0];
                    tile.f[r0][c0 + 1u] = w_acc[vn][1];
                    tile.f[r1][c0] = w_acc[vn][2];
                    tile.f[r1][c0 + 1u] = w_acc[vn][3];
                }
            }
        }
        __syncthreads();
        for (unsigned int idx = tid; idx < GDN_WY_C * d_vecs; idx += 256u) {
            unsigned int r = idx / d_vecs;
            unsigned int cv = (idx % d_vecs) << 2;
            *reinterpret_cast<float4*>(w_out + (size_t)r * k_dim + d0 + cv) =
                *reinterpret_cast<const float4*>(&tile.f[r][cv]);
        }
        __syncthreads();
    }

    // 5b. U_raw = A * diag(beta) * V via TF32 MMA with coalesced float4 loads and stores.
    for (unsigned int d0 = 0u; d0 < v_dim; d0 += 64u) {
        unsigned int d_tile = (v_dim - d0 < 64u) ? (v_dim - d0) : 64u;
        unsigned int d_vecs = d_tile >> 2;
        for (unsigned int idx = tid; idx < GDN_WY_C * d_vecs; idx += 256u) {
            unsigned int j = idx / d_vecs;
            unsigned int cv = (idx % d_vecs) << 2;
            float sc = beta_sh[j];
            float4 v = *reinterpret_cast<const float4*>(
                mixed + (chunk_pos + j) * conv_dim + 2u * key_width + h * v_dim + d0 + cv);
            tile.u_col[j][cv] = gdn_f32_to_tf32(sc * v.x);
            tile.u_col[j][cv + 1u] = gdn_f32_to_tf32(sc * v.y);
            tile.u_col[j][cv + 2u] = gdn_f32_to_tf32(sc * v.z);
            tile.u_col[j][cv + 3u] = gdn_f32_to_tf32(sc * v.w);
        }
        __syncthreads();

        float u_acc[4][4];
        if (n0 < d_tile) {
#pragma unroll
            for (int vn = 0; vn < 4; ++vn) {
                u_acc[vn][0] = 0.0f; u_acc[vn][1] = 0.0f; u_acc[vn][2] = 0.0f; u_acc[vn][3] = 0.0f;
            }
            for (unsigned int kk = 0u; kk < m0 + 16u; kk += 8u) {
                unsigned int a0 = mat.u[m0 + g][kk + lt];
                unsigned int a1 = mat.u[m0 + g + 8u][kk + lt];
                unsigned int a2 = mat.u[m0 + g][kk + lt + 4u];
                unsigned int a3 = mat.u[m0 + g + 8u][kk + lt + 4u];
#pragma unroll
                for (unsigned int vn = 0u; vn < 4u; ++vn) {
                    unsigned int col_base = n0 + vn * 8u;
                    if (col_base < d_tile) {
                        unsigned int b0 = tile.u_col[kk + lt][col_base + g];
                        unsigned int b1 = tile.u_col[kk + lt + 4u][col_base + g];
                        gdn_mma_tf32_m16n8k8(u_acc[vn][0], u_acc[vn][1], u_acc[vn][2], u_acc[vn][3], a0, a1, a2, a3,
                                             b0, b1);
                    }
                }
            }
        }
        __syncthreads();
        if (n0 < d_tile) {
#pragma unroll
            for (unsigned int vn = 0u; vn < 4u; ++vn) {
                unsigned int col_base = n0 + vn * 8u;
                if (col_base < d_tile) {
                    unsigned int c0 = col_base + lt * 2u;
                    tile.f[r0][c0] = u_acc[vn][0];
                    tile.f[r0][c0 + 1u] = u_acc[vn][1];
                    tile.f[r1][c0] = u_acc[vn][2];
                    tile.f[r1][c0 + 1u] = u_acc[vn][3];
                }
            }
        }
        __syncthreads();
        for (unsigned int idx = tid; idx < GDN_WY_C * d_vecs; idx += 256u) {
            unsigned int r = idx / d_vecs;
            unsigned int cv = (idx % d_vecs) << 2;
            *reinterpret_cast<float4*>(u_out + (size_t)r * v_dim + d0 + cv) =
                *reinterpret_cast<const float4*>(&tile.f[r][cv]);
        }
        __syncthreads();
    }

    // 6. Lower-triangular P[t][j] = exp(G[t] - G[j]) * (q[t] . k[j]) via TF32 MMA + coalesced float4 store.
#pragma unroll
    for (int vn = 0; vn < 4; ++vn) {
        acc[vn][0] = 0.0f; acc[vn][1] = 0.0f; acc[vn][2] = 0.0f; acc[vn][3] = 0.0f;
    }
    for (unsigned int d0 = 0u; d0 < k_dim; d0 += 64u) {
        unsigned int d_tile = (k_dim - d0 < 64u) ? (k_dim - d0) : 64u;
        unsigned int d_vecs = d_tile >> 2;
        for (unsigned int idx = tid; idx < GDN_WY_C * d_vecs; idx += 256u) {
            unsigned int row = idx / d_vecs;
            unsigned int cv = (idx % d_vecs) << 2;
            float4 qv = *reinterpret_cast<const float4*>(qn + (size_t)row * k_dim + d0 + cv);
            float4 kv = *reinterpret_cast<const float4*>(kn + (size_t)row * k_dim + d0 + cv);
            mat.u[row][cv] = gdn_f32_to_tf32(qv.x);
            mat.u[row][cv + 1u] = gdn_f32_to_tf32(qv.y);
            mat.u[row][cv + 2u] = gdn_f32_to_tf32(qv.z);
            mat.u[row][cv + 3u] = gdn_f32_to_tf32(qv.w);
            tile.u_row[row][cv] = gdn_f32_to_tf32(kv.x);
            tile.u_row[row][cv + 1u] = gdn_f32_to_tf32(kv.y);
            tile.u_row[row][cv + 2u] = gdn_f32_to_tf32(kv.z);
            tile.u_row[row][cv + 3u] = gdn_f32_to_tf32(kv.w);
        }
        __syncthreads();

        for (unsigned int kk = 0u; kk < d_tile; kk += 8u) {
            unsigned int a0 = mat.u[m0 + g][kk + lt];
            unsigned int a1 = mat.u[m0 + g + 8u][kk + lt];
            unsigned int a2 = mat.u[m0 + g][kk + lt + 4u];
            unsigned int a3 = mat.u[m0 + g + 8u][kk + lt + 4u];
#pragma unroll
            for (unsigned int vn = 0u; vn < 4u; ++vn) {
                unsigned int col_base = n0 + vn * 8u;
                if (col_base < m0 + 16u) {
                    unsigned int b0 = tile.u_row[col_base + g][kk + lt];
                    unsigned int b1 = tile.u_row[col_base + g][kk + lt + 4u];
                    gdn_mma_tf32_m16n8k8(acc[vn][0], acc[vn][1], acc[vn][2], acc[vn][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (unsigned int vn = 0u; vn < 4u; ++vn) {
        unsigned int c0 = n0 + vn * 8u + lt * 2u;
        unsigned int c1 = c0 + 1u;
        tile.f[r0][c0] = (c0 <= r0) ? (expf(g_r0 - g_sh[c0]) * acc[vn][0]) : 0.0f;
        tile.f[r0][c1] = (c1 <= r0) ? (expf(g_r0 - g_sh[c1]) * acc[vn][1]) : 0.0f;
        tile.f[r1][c0] = (c0 <= r1) ? (expf(g_r1 - g_sh[c0]) * acc[vn][2]) : 0.0f;
        tile.f[r1][c1] = (c1 <= r1) ? (expf(g_r1 - g_sh[c1]) * acc[vn][3]) : 0.0f;
    }
    __syncthreads();
    for (unsigned int idx = tid; idx < GDN_WY_C * 16u; idx += 256u) {
        unsigned int r = idx >> 4;
        unsigned int cv = (idx & 15u) << 2;
        *reinterpret_cast<float4*>(p_out + (size_t)r * GDN_WY_C + cv) =
            *reinterpret_cast<const float4*>(&tile.f[r][cv]);
    }
}

union GdnStateTileA {
    unsigned int mat[GDN_WY_C][36];   //  9,216 B: W/Q/P quarter (64x32, stride 36 = 4 mod 32 -> 0 conflicts)
    unsigned int kt[16][136];         //  8,704 B: K_scaled tile (16x128, stride 136 = 8 mod 32 -> 0 conflicts)
    float epi[GDN_WY_C][36];          //  9,216 B: coalesced float4 staging for U_raw read and O write
};

// Stage 2 (TF32 tensor-core fast path): keeps one 32-column tile of the f32 state S[k_dim][32]
// in `m16n8k8` register layout across all chunks of a sweep (`16` floats/thread across 8 warps),
// using 29.5 KB static shared memory (3 CTAs/SM), `(v_tile, head)` grid ordering so all v-tiles
// of a head share `qn/kn/w_in/p_in` hot in L2, coalesced `float4` loads/stores, and full f32
// state accumulation.
// Requires `k_dim % 16 == 0`, `v_dim % 32 == 0`, `k_dim <= 128`, `v_dim <= 128`.
// Grid: (v_dim / 32, heads_v, 1), block: (256, 1, 1).
extern "C" __global__ void gdn_chunk_state_and_out_tc(const float* qn_buf, const float* kn_buf, const float* g_buf,
                                                      const float* w_buf, const float* u_buf, const float* p_buf,
                                                      float* state, float* out, unsigned int heads_v,
                                                      unsigned int k_dim, unsigned int v_dim, unsigned int num_chunks) {
    __shared__ unsigned int s_tf32[64][40];            // 10,240 B (64 rows of S at a time, stride 40 -> 0 conflicts)
    __shared__ unsigned int delta_sh[GDN_WY_C][40];    // 10,240 B (stride 40 = 8 mod 32 -> 0 conflicts on col read)
    __shared__ GdnStateTileA tile_a;                   //  9,216 B (64x32 / 16x128 / float4 epilogue)
    __shared__ float g_sh[GDN_WY_C];                   //    256 B
    __shared__ float exp_g_sh[GDN_WY_C];               //    256 B

    unsigned int dv_base = blockIdx.x * GDN_WY_VTILE;
    unsigned int h = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int lt = lane & 3u;
    unsigned int warp_m = warp >> 1;   // 0..3 -> 16 rows of M=64
    unsigned int warp_n = warp & 1u;   // 0..1 -> 16 cols of N=32 (2 N-tiles of 8)
    unsigned int m0 = warp_m * 16u;
    unsigned int n0 = warp_n * 16u;
    unsigned int r0 = m0 + g;
    unsigned int r1 = r0 + 8u;
    unsigned int value_dim = heads_v * v_dim;
    float* base = state + (size_t)h * k_dim * v_dim;

    // Load S[k_dim][dv_base..dv_base+32] into exact m16n8k8 D-accumulator layout in registers.
    unsigned int sr0 = warp * 16u + g;
    unsigned int sr1 = sr0 + 8u;
    bool s_live = (warp * 16u) < k_dim;
    float s[4][4];
#pragma unroll
    for (unsigned int vn = 0u; vn < 4u; ++vn) {
        unsigned int vc0 = dv_base + vn * 8u + lt * 2u;
        if (s_live) {
            s[vn][0] = base[(size_t)sr0 * v_dim + vc0];
            s[vn][1] = base[(size_t)sr0 * v_dim + vc0 + 1u];
            s[vn][2] = base[(size_t)sr1 * v_dim + vc0];
            s[vn][3] = base[(size_t)sr1 * v_dim + vc0 + 1u];
        } else {
            s[vn][0] = 0.0f; s[vn][1] = 0.0f; s[vn][2] = 0.0f; s[vn][3] = 0.0f;
        }
    }

    for (unsigned int c_idx = 0u; c_idx < num_chunks; ++c_idx) {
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

        // 2a+2b inter-chunk: compute W @ S_{-1} and Q @ S_{-1} together in 64-row halves of K
        // so `s_tf32` is only 10 KB and shared between W and Q.
        float ws[2][4];
        float acc_o[2][4];
        ws[0][0] = 0.0f; ws[0][1] = 0.0f; ws[0][2] = 0.0f; ws[0][3] = 0.0f;
        ws[1][0] = 0.0f; ws[1][1] = 0.0f; ws[1][2] = 0.0f; ws[1][3] = 0.0f;
        acc_o[0][0] = 0.0f; acc_o[0][1] = 0.0f; acc_o[0][2] = 0.0f; acc_o[0][3] = 0.0f;
        acc_o[1][0] = 0.0f; acc_o[1][1] = 0.0f; acc_o[1][2] = 0.0f; acc_o[1][3] = 0.0f;

        for (unsigned int kh = 0u; kh < k_dim; kh += 64u) {
            unsigned int kh_len = (k_dim - kh < 64u) ? (k_dim - kh) : 64u;
            unsigned int w_base = kh >> 4;
            if (warp >= w_base && warp < w_base + 4u && s_live) {
                unsigned int lr0 = (warp - w_base) * 16u + g;
                unsigned int lr1 = lr0 + 8u;
#pragma unroll
                for (unsigned int vn = 0u; vn < 4u; ++vn) {
                    unsigned int c0 = vn * 8u + lt * 2u;
                    s_tf32[lr0][c0] = gdn_f32_to_tf32(s[vn][0]);
                    s_tf32[lr0][c0 + 1u] = gdn_f32_to_tf32(s[vn][1]);
                    s_tf32[lr1][c0] = gdn_f32_to_tf32(s[vn][2]);
                    s_tf32[lr1][c0 + 1u] = gdn_f32_to_tf32(s[vn][3]);
                }
            }
            __syncthreads();

            for (unsigned int q0 = 0u; q0 < kh_len; q0 += 32u) {
                unsigned int q_len = (kh_len - q0 < 32u) ? (kh_len - q0) : 32u;
                unsigned int q_vecs = q_len >> 2;
                // Load W[64 x q_len] with coalesced float4s.
                for (unsigned int idx = tid; idx < GDN_WY_C * q_vecs; idx += 256u) {
                    unsigned int r = idx / q_vecs;
                    unsigned int cv = (idx % q_vecs) << 2;
                    float4 v = *reinterpret_cast<const float4*>(w_in + (size_t)r * k_dim + kh + q0 + cv);
                    tile_a.mat[r][cv] = gdn_f32_to_tf32(v.x);
                    tile_a.mat[r][cv + 1u] = gdn_f32_to_tf32(v.y);
                    tile_a.mat[r][cv + 2u] = gdn_f32_to_tf32(v.z);
                    tile_a.mat[r][cv + 3u] = gdn_f32_to_tf32(v.w);
                }
                __syncthreads();
                for (unsigned int kk = 0u; kk < q_len; kk += 8u) {
                    unsigned int a0 = tile_a.mat[m0 + g][kk + lt];
                    unsigned int a1 = tile_a.mat[m0 + g + 8u][kk + lt];
                    unsigned int a2 = tile_a.mat[m0 + g][kk + lt + 4u];
                    unsigned int a3 = tile_a.mat[m0 + g + 8u][kk + lt + 4u];
#pragma unroll
                    for (unsigned int vn = 0u; vn < 2u; ++vn) {
                        unsigned int col = n0 + vn * 8u + g;
                        unsigned int b0 = s_tf32[q0 + kk + lt][col];
                        unsigned int b1 = s_tf32[q0 + kk + lt + 4u][col];
                        gdn_mma_tf32_m16n8k8(ws[vn][0], ws[vn][1], ws[vn][2], ws[vn][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                __syncthreads();

                // Load Q[64 x q_len] with coalesced float4s.
                for (unsigned int idx = tid; idx < GDN_WY_C * q_vecs; idx += 256u) {
                    unsigned int r = idx / q_vecs;
                    unsigned int cv = (idx % q_vecs) << 2;
                    float4 v = *reinterpret_cast<const float4*>(qn + (size_t)r * k_dim + kh + q0 + cv);
                    tile_a.mat[r][cv] = gdn_f32_to_tf32(v.x);
                    tile_a.mat[r][cv + 1u] = gdn_f32_to_tf32(v.y);
                    tile_a.mat[r][cv + 2u] = gdn_f32_to_tf32(v.z);
                    tile_a.mat[r][cv + 3u] = gdn_f32_to_tf32(v.w);
                }
                __syncthreads();
                for (unsigned int kk = 0u; kk < q_len; kk += 8u) {
                    unsigned int a0 = tile_a.mat[m0 + g][kk + lt];
                    unsigned int a1 = tile_a.mat[m0 + g + 8u][kk + lt];
                    unsigned int a2 = tile_a.mat[m0 + g][kk + lt + 4u];
                    unsigned int a3 = tile_a.mat[m0 + g + 8u][kk + lt + 4u];
#pragma unroll
                    for (unsigned int vn = 0u; vn < 2u; ++vn) {
                        unsigned int col = n0 + vn * 8u + g;
                        unsigned int b0 = s_tf32[q0 + kk + lt][col];
                        unsigned int b1 = s_tf32[q0 + kk + lt + 4u][col];
                        gdn_mma_tf32_m16n8k8(acc_o[vn][0], acc_o[vn][1], acc_o[vn][2], acc_o[vn][3], a0, a1, a2, a3,
                                             b0, b1);
                    }
                }
                __syncthreads();
            }
        }

        // Load U_raw[64 x 32] via coalesced float4s into tile_a.epi and build Delta = U_raw - W @ S_{-1}.
        for (unsigned int idx = tid; idx < GDN_WY_C * 8u; idx += 256u) {
            unsigned int r = idx >> 3;
            unsigned int cv = (idx & 7u) << 2;
            *reinterpret_cast<float4*>(&tile_a.epi[r][cv]) =
                *reinterpret_cast<const float4*>(u_in + (size_t)r * v_dim + dv_base + cv);
        }
        __syncthreads();
#pragma unroll
        for (unsigned int vn = 0u; vn < 2u; ++vn) {
            unsigned int lc0 = n0 + vn * 8u + lt * 2u;
            delta_sh[r0][lc0] = gdn_f32_to_tf32(tile_a.epi[r0][lc0] - ws[vn][0]);
            delta_sh[r0][lc0 + 1u] = gdn_f32_to_tf32(tile_a.epi[r0][lc0 + 1u] - ws[vn][1]);
            delta_sh[r1][lc0] = gdn_f32_to_tf32(tile_a.epi[r1][lc0] - ws[vn][2]);
            delta_sh[r1][lc0 + 1u] = gdn_f32_to_tf32(tile_a.epi[r1][lc0 + 1u] - ws[vn][3]);
        }
        __syncthreads();

        // Scale inter-chunk Q @ S_{-1} by exp(G[t]) and add intra-chunk P @ Delta in two 64x32 halves.
        float eg0 = exp_g_sh[r0];
        float eg1 = exp_g_sh[r1];
#pragma unroll
        for (unsigned int vn = 0u; vn < 2u; ++vn) {
            acc_o[vn][0] *= eg0;
            acc_o[vn][1] *= eg0;
            acc_o[vn][2] *= eg1;
            acc_o[vn][3] *= eg1;
        }

        for (unsigned int p0 = 0u; p0 < GDN_WY_C; p0 += 32u) {
            for (unsigned int idx = tid; idx < GDN_WY_C * 8u; idx += 256u) {
                unsigned int r = idx >> 3;
                unsigned int cv = (idx & 7u) << 2;
                float4 v = *reinterpret_cast<const float4*>(p_in + (size_t)r * GDN_WY_C + p0 + cv);
                tile_a.mat[r][cv] = gdn_f32_to_tf32(v.x);
                tile_a.mat[r][cv + 1u] = gdn_f32_to_tf32(v.y);
                tile_a.mat[r][cv + 2u] = gdn_f32_to_tf32(v.z);
                tile_a.mat[r][cv + 3u] = gdn_f32_to_tf32(v.w);
            }
            __syncthreads();

            if (p0 < m0 + 16u) {
                unsigned int p_end = (m0 + 16u - p0 < 32u) ? (m0 + 16u - p0) : 32u;
                for (unsigned int kk = 0u; kk < p_end; kk += 8u) {
                    unsigned int a0 = tile_a.mat[m0 + g][kk + lt];
                    unsigned int a1 = tile_a.mat[m0 + g + 8u][kk + lt];
                    unsigned int a2 = tile_a.mat[m0 + g][kk + lt + 4u];
                    unsigned int a3 = tile_a.mat[m0 + g + 8u][kk + lt + 4u];
#pragma unroll
                    for (unsigned int vn = 0u; vn < 2u; ++vn) {
                        unsigned int col = n0 + vn * 8u + g;
                        unsigned int b0 = delta_sh[p0 + kk + lt][col];
                        unsigned int b1 = delta_sh[p0 + kk + lt + 4u][col];
                        gdn_mma_tf32_m16n8k8(acc_o[vn][0], acc_o[vn][1], acc_o[vn][2], acc_o[vn][3], a0, a1, a2, a3,
                                             b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        // Flush O[64 x 32] with 100% coalesced float4 stores via tile_a.epi.
#pragma unroll
        for (unsigned int vn = 0u; vn < 2u; ++vn) {
            unsigned int lc0 = n0 + vn * 8u + lt * 2u;
            tile_a.epi[r0][lc0] = acc_o[vn][0];
            tile_a.epi[r0][lc0 + 1u] = acc_o[vn][1];
            tile_a.epi[r1][lc0] = acc_o[vn][2];
            tile_a.epi[r1][lc0 + 1u] = acc_o[vn][3];
        }
        __syncthreads();
        size_t chunk_pos = (size_t)c_idx * GDN_WY_C;
        for (unsigned int idx = tid; idx < GDN_WY_C * 8u; idx += 256u) {
            unsigned int r = idx >> 3;
            unsigned int cv = (idx & 7u) << 2;
            *reinterpret_cast<float4*>(out + (chunk_pos + r) * value_dim + h * v_dim + dv_base + cv) =
                *reinterpret_cast<const float4*>(&tile_a.epi[r][cv]);
        }

        // 2c. State update in f32 registers: S_{C-1} = exp(G[C-1]) * S_{-1} + K_scaled^T * Delta.
        float g_last = g_sh[GDN_WY_C - 1u];
        float chunk_decay = expf(g_last);
#pragma unroll
        for (int vn = 0; vn < 4; ++vn) {
            s[vn][0] *= chunk_decay;
            s[vn][1] *= chunk_decay;
            s[vn][2] *= chunk_decay;
            s[vn][3] *= chunk_decay;
        }
        if (tid < GDN_WY_C) exp_g_sh[tid] = expf(g_last - g_sh[tid]);
        __syncthreads();

        unsigned int k_vecs = k_dim >> 2;
        for (unsigned int j0 = 0u; j0 < GDN_WY_C; j0 += 16u) {
            for (unsigned int idx = tid; idx < 16u * k_vecs; idx += 256u) {
                unsigned int u = idx / k_vecs;
                unsigned int cv = (idx % k_vecs) << 2;
                float sc = exp_g_sh[j0 + u];
                float4 v = *reinterpret_cast<const float4*>(kn + (size_t)(j0 + u) * k_dim + cv);
                tile_a.kt[u][cv] = gdn_f32_to_tf32(v.x * sc);
                tile_a.kt[u][cv + 1u] = gdn_f32_to_tf32(v.y * sc);
                tile_a.kt[u][cv + 2u] = gdn_f32_to_tf32(v.z * sc);
                tile_a.kt[u][cv + 3u] = gdn_f32_to_tf32(v.w * sc);
            }
            __syncthreads();

            if (s_live) {
                for (unsigned int jj = 0u; jj < 16u; jj += 8u) {
                    unsigned int a0 = tile_a.kt[jj + lt][sr0];
                    unsigned int a1 = tile_a.kt[jj + lt][sr1];
                    unsigned int a2 = tile_a.kt[jj + lt + 4u][sr0];
                    unsigned int a3 = tile_a.kt[jj + lt + 4u][sr1];
#pragma unroll
                    for (unsigned int vn = 0u; vn < 4u; ++vn) {
                        unsigned int col = vn * 8u + g;
                        unsigned int b0 = delta_sh[j0 + jj + lt][col];
                        unsigned int b1 = delta_sh[j0 + jj + lt + 4u][col];
                        gdn_mma_tf32_m16n8k8(s[vn][0], s[vn][1], s[vn][2], s[vn][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (s_live) {
#pragma unroll
        for (unsigned int vn = 0u; vn < 4u; ++vn) {
            unsigned int vc0 = dv_base + vn * 8u + lt * 2u;
            base[(size_t)sr0 * v_dim + vc0] = s[vn][0];
            base[(size_t)sr0 * v_dim + vc0 + 1u] = s[vn][1];
            base[(size_t)sr1 * v_dim + vc0] = s[vn][2];
            base[(size_t)sr1 * v_dim + vc0 + 1u] = s[vn][3];
        }
    }
}

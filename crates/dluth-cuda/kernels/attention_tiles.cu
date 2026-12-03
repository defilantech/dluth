// Attention for a sweep of query tokens, fused: the scores, the softmax and the weighted
// sums of the values in one launch, on the tensor cores.
//
// The kernels that take the inputs as they are (attention.cu) compute one score, or one
// output element, with a thread walking the whole length of a product, and they write the
// weights to a buffer of the run's own. A sweep of more than sixteen positions used to do
// its scores and its sums in two launches per part, with `attn_softmax` between them and
// that buffer in between. Here one block owns 64 queries of one head, keeps the scores, the
// softmax, the weights and the running sums in registers, and never stores a weight to any
// buffer.
//
// The block's queries are absolute positions, and so are its keys: the score of the query at
// position `at` for the key at position p is entry `at - p` of the query's view. A query
// sees the `tokens_seen(at, window)` tokens ending at itself, and its head's sink, which
// carries no value: it enters the softmax's denominator and never the sum.
//
// Every operand goes in as two FP16 pieces that count to about 22 significant bits, and the
// products keep the three pairs that matter (hi*hi, hi*lo, lo*hi), so a score or a sum
// differs from the CPU reference's only in the order of the additions and in a term of
// 2^-22. The pieces are FP16, not BF16, because each FP16 piece carries three more mantissa
// bits. What the kernel builds is inside FP16's range: the queries and the keys are
// length-clipped, the values are normalized, and a weight is below one. The table is the
// model's own, and a value of it past the range is taken as 65504 with its second piece
// carrying what is left. The accumulation is 32-bit floats.
//
// The relative-position term is a product too: for a warp's 16 queries and the 32 distances
// a step of 16 keys spans, the profile is the queries' relative vectors (16 by rel_dim)
// times the table's columns for those distances (rel_dim by 32). It is the one tile that
// must round through shared memory: the distance a row needs is `row + 15 - key`, a per-row
// shift the register layout cannot fold. The table's columns are zeroed where the distance
// is negative or past `reach`, so an entry outside the term gets nothing added.
//
// The keys and values are streamed from the pass's two-piece copy of the history, which
// `attn_split_rows` writes beside the float rows, so a step's bytes go to shared memory
// without a conversion per block. The keys are double buffered and the values are loaded
// while the scores and the softmax run.
//
// CPU reference: sinkattn::attend and sinkattn::distance_profile, per query and head, with
// the same rounding of the operands the kernel loads.
#include <mma.h>
#include <cuda_fp16.h>
#include "common.cuh"

// Warps to a block, and queries to each warp: a block owns BF_Q consecutive queries of one
// head, one warp to 16 of them.
#define BF_WARPS 4
#define BF_ROWS 16
#define BF_Q (BF_WARPS * BF_ROWS)

// Keys a step takes, the columns a head is padded to (a stride the warp matrix functions
// take and eight halfs more than the head), and the distances a step of 16 keys spans
// against a warp's 16 rows (at most 31, rounded up to 32).
#define BF_BC 16
#define BF_D 128
#define BF_DS 136
#define BF_REL 32
#define BF_RP 16

// Output tiles of eight columns, and k-steps of sixteen columns, for the widest head.
#define BF_DT (BF_D / 8)
#define BF_KSTEPS (BF_D / 16)

// The block's planes: two stages of two pieces of keys, then two pieces of values. The
// queries are staged in the same space, a half of the block at a time (two pieces of 32
// rows is exactly the four key planes). The profile is one float tile a warp, the table's
// columns two half tiles a warp, and the queries' relative vectors two half tiles a warp.
#define BF_PLANES (4 * BF_BC * BF_DS + 2 * BF_BC * BF_DS)
#define BF_RELS (BF_WARPS * BF_ROWS * BF_REL * 4)
#define BF_TBLS (BF_WARPS * 2 * BF_REL * BF_RP * 2)
#define BF_REVS (BF_WARPS * 2 * BF_ROWS * BF_RP * 2)
#define BF_SMEM (BF_PLANES * 2 + BF_RELS + BF_TBLS + BF_REVS)
static_assert(BF_SMEM <= 48 * 1024, "the fused attention kernel asks for more static shared memory than there is");
static_assert(2 * 32 * BF_DS <= BF_PLANES, "the queries' staging does not fit the key planes");

// The FP16 nearest to a float, ties to even, but for one case: a value beyond the largest
// FP16 is taken as the largest, so that the second piece can carry the rest.
__device__ __forceinline__ unsigned short f16_nearest(float f) {
    if (f != f) return (unsigned short)0x7e00u;
    f = fminf(65504.0f, fmaxf(-65504.0f, f));
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ float f16_as_float(unsigned short h) {
    return __half2float(__ushort_as_half(h));
}

// A float as the two FP16 values that add up to it to about 22 bits: the nearest, and the
// nearest to what that left over.
__device__ __forceinline__ void f16_two(float f, unsigned short* hi, unsigned short* lo) {
    *hi = f16_nearest(f);
    *lo = f16_nearest(f - f16_as_float(*hi));
}

// m16n8k16 .row.col: A is row-major (MxK), B column-major (KxN); c accumulates into d.
__device__ __forceinline__ void mma_f16(float* d, const unsigned* a, const unsigned* b, const float* c) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]),
          "f"(c[3]));
}

// cvt.rn.f16x2.f32 takes (hi, lo): the first source becomes the HIGH half.
__device__ __forceinline__ unsigned pack_f16x2(float lo, float hi) {
    unsigned r;
    asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// The low piece of a pair: each rounded to its nearest FP16 first, then what each left over.
__device__ __forceinline__ unsigned pack_pair_lo(float a, float b) {
    float ra = a - f16_as_float(f16_nearest(a));
    float rb = b - f16_as_float(f16_nearest(b));
    return pack_f16x2(ra, rb);
}

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// Each lane supplies one 16-byte row address; the hardware distributes the 8 by 8 tiles
// into the fragment layout the mma wants.
__device__ __forceinline__ void ldmatrix_x4(unsigned* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldmatrix_x2(unsigned* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldmatrix_x2_trans(unsigned* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(smem_u32(p)));
}

// src_size 0 zero-fills without reading, keeping out-of-range rows and columns zero.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, unsigned int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_u32(dst)), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// The two FP16 pieces of the rows just stored, beside the float rows. The pieces' rows are
// padded to a stride of whole 16-byte chunks so the kernel can stream them.
extern "C" __global__ void attn_split_rows(const float* rows, unsigned short* hi, unsigned short* lo,
                                           unsigned int dim, unsigned int kv_heads, unsigned int stride,
                                           unsigned long long cap, unsigned long long pos, unsigned int batch) {
    // 64-bit: the host allows `kv_heads`, `stride` and `batch` past what a 32-bit product holds.
    unsigned long long per_row = (unsigned long long)kv_heads * stride;
    for (unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x; i < (unsigned long long)batch * per_row;
         i += blockDim.x * gridDim.x) {
        unsigned long long r = i / per_row, rest = i % per_row;
        unsigned int head = (unsigned int)(rest / stride), d = (unsigned int)(rest % stride);
        float x = (d < dim) ? rows[(size_t)r * kv_heads * dim + (size_t)head * dim + d] : 0.0f;
        unsigned long long at = ((pos + r) % cap) * per_row + head * (unsigned long long)stride + d;
        f16_two(x, &hi[at], &lo[at]);
    }
}

extern "C" __global__ __launch_bounds__(BF_WARPS * 32) void attn_flash_mma(
    const float* q, const unsigned short* khi, const unsigned short* klo, const unsigned short* vhi,
    const unsigned short* vlo, const float* rel, const float* table, const float* sinks, float* out,
    unsigned int heads, unsigned int kv_heads, unsigned int dim, unsigned int rel_dim, unsigned int reach,
    float scale, unsigned long long pos, unsigned long long window, unsigned long long cap, unsigned int stride,
    unsigned int batch) {
    __shared__ __align__(32) unsigned short planes[BF_PLANES];
    __shared__ __align__(32) float rel_s[BF_WARPS][BF_ROWS][BF_REL];
    __shared__ __align__(32) unsigned short tbl_s[BF_WARPS][2][BF_REL][BF_RP];
    __shared__ __align__(32) unsigned short relv_s[BF_WARPS][2][BF_ROWS][BF_RP];

    unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32, tid = threadIdx.x;
    unsigned int group = lane / 4, tig = lane % 4;
    unsigned int q_tiles = (batch + BF_Q - 1) / BF_Q;
    unsigned int h = blockIdx.x / q_tiles, qt = blockIdx.x % q_tiles;
    unsigned int first = qt * BF_Q;
    unsigned int kvh = h / (heads / kv_heads);
    unsigned int rel_chunks = (rel_dim + BF_RP - 1) / BF_RP;
    // The batch row of this warp's first query.
    unsigned int rbase = first + warp * BF_ROWS;

    // The block's queries, a half at a time (two warps each), as two pieces. Their relative
    // vectors come with them, into the warp's own tile.
    unsigned short* qhi = planes;
    unsigned short* qlo = planes + 32 * BF_DS;
    unsigned qa_hi[BF_KSTEPS][4], qa_lo[BF_KSTEPS][4];
    for (int half = 0; half < 2; ++half) {
        for (unsigned int i = tid; i < 32 * BF_D; i += BF_WARPS * 32) {
            unsigned int r = i / BF_D, d = i % BF_D;
            unsigned int at = first + half * 32 + r;
            f16_two((at < batch && d < dim) ? q[((size_t)at * heads + h) * dim + d] : 0.0f, &qhi[r * BF_DS + d],
                     &qlo[r * BF_DS + d]);
        }
        __syncthreads();
        if ((int)(warp / 2) == half) {
#pragma unroll
            for (int ks = 0; ks < BF_KSTEPS; ++ks) {
                unsigned int qrow = (warp % 2) * BF_ROWS + ((lane / 8) % 2) * 8 + (lane % 8);
                unsigned int qcol = ks * 16 + (lane / 16) * 8;
                ldmatrix_x4(qa_hi[ks], &qhi[qrow * BF_DS + qcol]);
                ldmatrix_x4(qa_lo[ks], &qlo[qrow * BF_DS + qcol]);
            }
        }
        __syncthreads();
    }

    // The tokens any query of the block sees: from the oldest the first of them sees to the
    // last query's own position, both absolute.
    unsigned long long at0 = pos + first;
    unsigned long long start = at0 + 1 - tokens_seen(at0, window);
    unsigned long long end = pos + (batch < first + BF_Q ? batch : first + BF_Q);
    unsigned long long steps = (start < end) ? (end - start + BF_BC - 1) / BF_BC : 0;

    // The running softmax and sum of each of the lane's two rows: the sink starts the
    // maximum, and it is the whole of the sum's first 1 (it carries no value). A row past
    // the last query of the batch is masked throughout and never written.
    unsigned int row_b0 = rbase + group, row_b1 = row_b0 + 8;
    float m_run[2], l_run[2] = {1.0f, 1.0f};
    m_run[0] = (row_b0 < batch) ? sinks[(size_t)row_b0 * heads + h] : 0.0f;
    m_run[1] = (row_b1 < batch) ? sinks[(size_t)row_b1 * heads + h] : 0.0f;
    float o[BF_DT][4] = {};

    // The keys, two stages, two pieces each; and the values, one stage, two pieces. A stage
    // is a fixed step through the planes, because an array a runtime index picks from would
    // live in local memory.
    auto k_hi = [&](int stage) { return planes + (size_t)stage * 2 * BF_BC * BF_DS; };
    auto k_lo = [&](int stage) { return planes + ((size_t)stage * 2 + 1) * BF_BC * BF_DS; };
    unsigned short* const v_hi = planes + 4 * BF_BC * BF_DS;
    unsigned short* const v_lo = planes + 5 * BF_BC * BF_DS;

    // A step's keys or values into a stage: a whole 16-byte chunk of the head's padded row
    // where the token is in the batch, and zeros where either ends.
    auto stage = [&](unsigned short* dst_hi, unsigned short* dst_lo, unsigned long long step,
                     const unsigned short* src_hi, const unsigned short* src_lo) {
        for (unsigned int i = tid; i < 2 * BF_BC * (BF_D / 8); i += BF_WARPS * 32) {
            unsigned int p = i / (BF_BC * (BF_D / 8));
            unsigned int r = (i / (BF_D / 8)) % BF_BC;
            unsigned int c = i % (BF_D / 8);
            unsigned long long at = step + r;
            unsigned int d = c * 8;
            unsigned short* dst = (p ? dst_lo : dst_hi) + r * BF_DS + d;
            if (at < end && d < stride) {
                // A whole chunk of the head's padded row: its columns past `dim` are zero,
                // which is what the product needs to see there. The copy is 16 bytes
                // whatever the head is, and its source is inside the row.
                unsigned long long row = ((at % cap) * kv_heads + kvh) * (unsigned long long)stride + d;
                cp_async16(dst, (p ? src_lo : src_hi) + row, 16);
            } else {
                // Past the batch, or past the head's padded row: no copy, and no stale tile.
                unsigned int* zero = (unsigned int*)dst;
                zero[0] = 0;
                zero[1] = 0;
                zero[2] = 0;
                zero[3] = 0;
            }
        }
    };

    stage(k_hi(0), k_lo(0), start, khi, klo);
    cp_async_commit();

    for (unsigned long long t = 0; t < steps; ++t) {
        unsigned long long step = start + t * BF_BC;
        int s = (int)(t & 1);
        cp_async_wait<0>();
        __syncthreads();

        // The values of this step and the keys of the next: both load while the scores and
        // the softmax run. The values are the first group, so one wait leaves the keys in
        // flight for the next step.
        stage(v_hi, v_lo, step, vhi, vlo);
        cp_async_commit();
        stage(k_hi(1 - s), k_lo(1 - s), step + BF_BC, khi, klo);
        cp_async_commit();

        // The warp's 16 queries against the step's 16 keys: two pieces each, three pairs.
        float sc[BF_BC / 8][4] = {};
#pragma unroll
        for (int nt = 0; nt < BF_BC / 8; ++nt) {
#pragma unroll
            for (int ks = 0; ks < BF_KSTEPS; ++ks) {
                unsigned int krow = nt * 8 + (lane % 8);
                unsigned int kcol = ks * 16 + ((lane % 16) / 8) * 8;
                unsigned kb_hi[2], kb_lo[2];
                ldmatrix_x2(kb_hi, &k_hi(s)[krow * BF_DS + kcol]);
                ldmatrix_x2(kb_lo, &k_lo(s)[krow * BF_DS + kcol]);
                mma_f16(sc[nt], qa_hi[ks], kb_hi, sc[nt]);
                mma_f16(sc[nt], qa_hi[ks], kb_lo, sc[nt]);
                mma_f16(sc[nt], qa_lo[ks], kb_hi, sc[nt]);
            }
        }

        // The relative-position term: the queries' vectors times the table's columns for the
        // distances this step spans, at the warp's own offset.
        float prof[BF_REL / 8][4] = {};
        long long d_base = (long long)(pos + rbase) - (long long)step - (BF_BC - 1);
#pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            if ((unsigned int)kc < rel_chunks) {
                for (unsigned int i = lane; i < BF_ROWS * BF_RP; i += 32) {
                    unsigned int r = i / BF_RP, c = i % BF_RP;
                    unsigned int at = first + warp * BF_ROWS + r;
                    unsigned int k = kc * BF_RP + c;
                    float x = (at < batch && k < rel_dim) ? rel[((size_t)at * heads + h) * rel_dim + k] : 0.0f;
                    f16_two(x, &relv_s[warp][0][r][c], &relv_s[warp][1][r][c]);
                }
                for (unsigned int i = lane; i < BF_REL * BF_RP; i += 32) {
                    unsigned int n = i / BF_RP, c = i % BF_RP;
                    unsigned int k = kc * BF_RP + c;
                    long long d = d_base + (long long)n;
                    float x = (k < rel_dim && d >= 0 && d < (long long)reach) ? table[(size_t)k * reach + (size_t)d] : 0.0f;
                    f16_two(x, &tbl_s[warp][0][n][c], &tbl_s[warp][1][n][c]);
                }
                __syncwarp();
                unsigned ra_hi[4], ra_lo[4];
                ldmatrix_x4(ra_hi, &relv_s[warp][0][((lane / 8) % 2) * 8 + (lane % 8)][(lane / 16) * 8]);
                ldmatrix_x4(ra_lo, &relv_s[warp][1][((lane / 8) % 2) * 8 + (lane % 8)][(lane / 16) * 8]);
#pragma unroll
                for (int nt = 0; nt < BF_REL / 8; ++nt) {
                    unsigned int krow = nt * 8 + (lane % 8);
                    unsigned int kcol = ((lane % 16) / 8) * 8;
                    unsigned tb_hi[2], tb_lo[2];
                    ldmatrix_x2(tb_hi, &tbl_s[warp][0][krow][kcol]);
                    ldmatrix_x2(tb_lo, &tbl_s[warp][1][krow][kcol]);
                    mma_f16(prof[nt], ra_hi, tb_hi, prof[nt]);
                    mma_f16(prof[nt], ra_hi, tb_lo, prof[nt]);
                    mma_f16(prof[nt], ra_lo, tb_hi, prof[nt]);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < BF_REL / 8; ++nt) {
            rel_s[warp][group][nt * 8 + 2 * tig] = prof[nt][0];
            rel_s[warp][group][nt * 8 + 2 * tig + 1] = prof[nt][1];
            rel_s[warp][group + 8][nt * 8 + 2 * tig] = prof[nt][2];
            rel_s[warp][group + 8][nt * 8 + 2 * tig + 1] = prof[nt][3];
        }
        __syncwarp();

        // Scale, add the relative term, and mask to nothing where the key is after the query,
        // older than its view, or past the batch.
#pragma unroll
        for (int nt = 0; nt < BF_BC / 8; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                unsigned int row = group + (c >= 2 ? 8 : 0);
                unsigned int key = nt * 8 + 2 * tig + (c & 1);
                unsigned int rb = rbase + row;
                unsigned long long at_row = pos + rb;
                unsigned long long at_key = step + key;
                unsigned long long seen = tokens_seen(at_row, window);
                bool ok = rb < batch && at_key < end && at_key <= at_row && at_row - at_key < seen;
                sc[nt][c] =
                    ok ? sc[nt][c] * scale + rel_s[warp][row][row + (BF_BC - 1) - key] : -INFINITY;
            }
        }

        // The row-wise tile maximum, then the online update: each row's four lanes fold
        // their two-column pairs before the two shuffles.
        float tmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < BF_BC / 8; ++nt) {
            tmax[0] = fmaxf(tmax[0], fmaxf(sc[nt][0], sc[nt][1]));
            tmax[1] = fmaxf(tmax[1], fmaxf(sc[nt][2], sc[nt][3]));
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffu, tmax[r], 1));
            tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffu, tmax[r], 2));
        }
        float m_new[2], alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            m_new[r] = fmaxf(m_run[r], tmax[r]);
            // A sink (or a score) that is not a number stays one.
            if (m_run[r] != m_run[r] || tmax[r] != tmax[r]) m_new[r] = m_run[r] + tmax[r];
            alpha[r] = (m_new[r] > m_run[r]) ? __expf(m_run[r] - m_new[r]) : 1.0f;
        }
#pragma unroll
        for (int nd = 0; nd < BF_DT; ++nd) {
            o[nd][0] *= alpha[0];
            o[nd][1] *= alpha[0];
            o[nd][2] *= alpha[1];
            o[nd][3] *= alpha[1];
        }
        float rsum[2] = {};
#pragma unroll
        for (int nt = 0; nt < BF_BC / 8; ++nt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int r = c >= 2 ? 1 : 0;
                // A masked key is -INFINITY, so a row whose maximum is -INFINITY (a sink of
                // -INFINITY into a masked tile) adds nothing: zero, not exp(0).
                float e = (m_new[r] == -INFINITY) ? 0.0f : __expf(sc[nt][c] - m_new[r]);
                sc[nt][c] = e;
                rsum[r] += e;
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rsum[r] += __shfl_xor_sync(0xffffffffu, rsum[r], 1);
            rsum[r] += __shfl_xor_sync(0xffffffffu, rsum[r], 2);
            l_run[r] = l_run[r] * alpha[r] + rsum[r];
            m_run[r] = m_new[r];
        }

        // The values of this step are in; the next step's keys can stay in flight.
        cp_async_wait<1>();
        __syncthreads();

        // The step's weights, two pieces each, against the values. Two n-adjacent score
        // tiles are the A fragment the product takes: no packing through shared memory.
        unsigned pa_hi[4], pa_lo[4];
#pragma unroll
        for (int kt = 0; kt < BF_BC / 16; ++kt) {
            pa_hi[0] = pack_f16x2(sc[2 * kt][0], sc[2 * kt][1]);
            pa_hi[1] = pack_f16x2(sc[2 * kt][2], sc[2 * kt][3]);
            pa_hi[2] = pack_f16x2(sc[2 * kt + 1][0], sc[2 * kt + 1][1]);
            pa_hi[3] = pack_f16x2(sc[2 * kt + 1][2], sc[2 * kt + 1][3]);
            pa_lo[0] = pack_pair_lo(sc[2 * kt][0], sc[2 * kt][1]);
            pa_lo[1] = pack_pair_lo(sc[2 * kt][2], sc[2 * kt][3]);
            pa_lo[2] = pack_pair_lo(sc[2 * kt + 1][0], sc[2 * kt + 1][1]);
            pa_lo[3] = pack_pair_lo(sc[2 * kt + 1][2], sc[2 * kt + 1][3]);
#pragma unroll
            for (int nd = 0; nd < BF_DT; ++nd) {
                unsigned int vrow = kt * 16 + ((lane % 16) / 8) * 8 + (lane % 8);
                unsigned vb_hi[2], vb_lo[2];
                ldmatrix_x2_trans(vb_hi, &v_hi[vrow * BF_DS + nd * 8]);
                ldmatrix_x2_trans(vb_lo, &v_lo[vrow * BF_DS + nd * 8]);
                mma_f16(o[nd], pa_hi, vb_hi, o[nd]);
                mma_f16(o[nd], pa_hi, vb_lo, o[nd]);
                mma_f16(o[nd], pa_lo, vb_hi, o[nd]);
            }
        }
        // The values are rewritten next step: every warp is done with them.
        __syncthreads();
    }

    // Each query's sum divided by the sum of its weights, less the sink's (which carries no
    // value). Past the last query of the batch nothing is written.
    float inv_l[2] = {1.0f / l_run[0], 1.0f / l_run[1]};
#pragma unroll
    for (int nd = 0; nd < BF_DT; ++nd) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            unsigned int rb = rbase + group + (c >= 2 ? 8 : 0);
            unsigned int d = nd * 8 + 2 * tig + (c & 1);
            if (rb < batch && d < dim) out[((size_t)rb * heads + h) * dim + d] = o[nd][c] * inv_l[c >= 2 ? 1 : 0];
        }
    }
}

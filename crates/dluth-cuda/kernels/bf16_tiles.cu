// A BF16 matrix times many vectors on the tensor cores:
//     y[v][r] = sum over c of w[r][c] * x[v][c]
// The same product as matmat_bf16.cu makes, for the case that pays here: one matrix and
// hundreds of vectors at once, as when a prompt is read in wide sweeps. There a thread
// multiplies and adds one pair of numbers at a time; a tensor core multiplies a 16 by 16
// tile by another in one instruction.
//
// The tensor cores take 16-bit floats and add up in 32-bit floats. BF16 is one of the
// formats they take, so:
//   * The weights go in as they are stored. Nothing is converted and nothing is lost.
//   * An input goes in as two BF16 values that add up to it: the BF16 nearest to it, and the
//     BF16 nearest to what that left over. Both are multiplied and added into the same sums,
//     so an input counts to about 17 significant bits where a float has 24. (One value
//     alone, 8 bits, moves the real model's scores past their bar; the experts' kernel
//     measured the same for one 16-bit float and uses two.) A finite value beyond the
//     largest BF16 gives the largest first, with the rest carried by the second; a value too
//     small for one BF16 is carried by the two of them, and a value below both rounds to
//     zero. What is not a number stays so.
//
// Two steps. bf16_pack writes the inputs as their two pieces, in groups of BFT_GROUP vectors,
// zero for a vector past the last, the pieces one after the other in two equal blocks:
//     packed[p][group][c][v] = piece p of x[group * BFT_GROUP + v][c]
// Then a block takes BFT_BM rows of the matrix and one group's BFT_GROUP vectors, and walks
// the columns BFT_BK at a time: all 256 threads copy the step's rows of weights and vectors
// into shared memory, and each warp multiplies its own 32 rows by 32 vectors from there, once
// per piece. What limits a tensor-core kernel is not the arithmetic but getting the tiles to
// it, so the copies are coalesced and every byte a block copies serves eight warps.
//
// cols is a multiple of 16. rows and the number of vectors are anything from 1: a last tile
// of fewer than BFT_BM rows, a last group of fewer than BFT_GROUP vectors and a last step of
// fewer than BFT_BK columns are filled with zeros, and the outputs they would add to are
// never written. `w` and `packed` are 32-byte aligned, which the wrapper requires and the
// 16-byte vector copies keep; a row of `w` is a multiple of 32 bytes because cols is a
// multiple of 16, and every tile the warp matrix functions read starts a multiple of 32
// bytes into the block's shared memory, which is aligned to 32.
// CPU reference: dluth_kernels::cpu::matvec_bf16 on the two pieces added, once per vector.
#include <mma.h>
#include <cuda_bf16.h>
#include "common.cuh"

// Vectors a packed group holds, rows a block takes, columns a step takes, halfs added to a
// row of the weights' tile and to a row of the vectors' tile, warps to a block.
#define BFT_GROUP 64
#define BFT_BM 128
#define BFT_BK 32
#define BFT_APAD 8
#define BFT_BPAD 16
#define BFT_WARPS 8
// The block's rows of weights and its pieces of the step's vectors, in halfs. A vector's row
// is padded so that each piece's tile starts 32 bytes into the shared memory; the weights'
// tiles start at rows that are multiples of 16 of a 80-byte stride, which is 32 bytes too.
// The epilogue's floats (BFT_WARPS * 256 of them, 8192 bytes) fit in the same space.
#define BFT_AS (BFT_BM * (BFT_BK + BFT_APAD))
#define BFT_BROW (BFT_GROUP + BFT_BPAD)
#define BFT_BS (BFT_BK * 2 * BFT_BROW)
#define BFT_SMEM ((BFT_AS + BFT_BS) * 2)

// Vectors a pack block transposes side by side, and columns of the matrix it takes.
#define BFP_TILE 32
#define BFP_COLUMNS 32

extern "C" __global__ void bf16_pack(const float* x, unsigned short* packed, unsigned int cols, unsigned int n) {
    // A tile of vectors against columns, carried through shared memory so that both the
    // read of x and the write of packed have a warp reading or writing side by side.
    __shared__ unsigned short tile[2][BFP_TILE][BFP_COLUMNS + 1];
    // A block takes 32 vectors, but a group is 64: the grid covers whole groups, so that the
    // vectors past the last are written as zeros too.
    unsigned int vtiles = ((n + BFT_GROUP - 1) / BFT_GROUP) * 2;
    unsigned int v0 = (blockIdx.x % vtiles) * BFP_TILE;
    unsigned int c0 = (blockIdx.x / vtiles) * BFP_COLUMNS;
    // A group's vectors lie side by side, so this tile is the first or the second half of one.
    unsigned int group = v0 / BFT_GROUP;
    unsigned int within = v0 % BFT_GROUP;
    // The second piece's block starts after the first's, the same length.
    unsigned long long block = (unsigned long long)((n + BFT_GROUP - 1) / BFT_GROUP) * cols * BFT_GROUP;
    // A warp reads 32 columns of one vector: 128 bytes of consecutive floats.
    for (unsigned int j = 0; j < BFP_TILE / 8; ++j) {
        unsigned int v = threadIdx.y + j * 8;
        unsigned int c = threadIdx.x;
        unsigned int vector = v0 + v;
        if (vector < n && c0 + c < cols) {
            bf16_two(x[(size_t)vector * cols + c0 + c], &tile[0][v][c], &tile[1][v][c]);
        } else {
            tile[0][v][c] = 0;
            tile[1][v][c] = 0;
        }
    }
    __syncthreads();
    // A warp writes 32 vectors of one column: 64 bytes of consecutive halfs, once per piece.
    for (unsigned int j = 0; j < BFP_COLUMNS / 8; ++j) {
        unsigned int c = threadIdx.y + j * 8;
        unsigned int v = threadIdx.x;
        if (c0 + c < cols) {
            size_t at = ((size_t)group * cols + c0 + c) * BFT_GROUP + within + v;
            packed[at] = tile[0][v][c];
            packed[block + at] = tile[1][v][c];
        }
    }
}

// Vectorized bf16_pack: each 256-thread block packs one full 64-vector group by 32 columns using
// coalesced `float4` reads of `x` and coalesced `uint4` (8-half, 16-byte) stores to `packed`,
// producing bit-identical output to `bf16_pack`.
// Requires `cols % 16 == 0`, 16-byte aligned `x`, and 32-byte aligned `packed`.
// Grid: (n.div_ceil(64) * cols.div_ceil(32), 1, 1), block: (256, 1, 1).
extern "C" __global__ void bf16_pack_vec4(const float* x, unsigned short* packed, unsigned int cols, unsigned int n) {
    // 32 cols x 64 vectors, padded to 72 halfs (144 B, 16-byte aligned & bank-conflict-free).
    __shared__ alignas(16) unsigned short tile[2][32][72];
    unsigned int num_groups = (n + BFT_GROUP - 1u) / BFT_GROUP;
    unsigned int group = blockIdx.x % num_groups;
    unsigned int c0 = (blockIdx.x / num_groups) * 32u;
    unsigned long long block = (unsigned long long)num_groups * cols * BFT_GROUP;
    unsigned int tid = threadIdx.x;

    // 64 vectors x 8 float4s = 512 float4s -> 2 float4s per thread.
    for (unsigned int idx = tid; idx < BFT_GROUP * 8u; idx += 256u) {
        unsigned int v = idx >> 3;
        unsigned int c4 = (idx & 7u) << 2;
        unsigned int vec = group * BFT_GROUP + v;
        if (vec < n && c0 + c4 < cols) {
            float4 fv = *reinterpret_cast<const float4*>(x + (size_t)vec * cols + c0 + c4);
            unsigned short h0, l0, h1, l1, h2, l2, h3, l3;
            bf16_two(fv.x, &h0, &l0);
            bf16_two(fv.y, &h1, &l1);
            bf16_two(fv.z, &h2, &l2);
            bf16_two(fv.w, &h3, &l3);
            tile[0][c4][v] = h0;
            tile[0][c4 + 1u][v] = h1;
            tile[0][c4 + 2u][v] = h2;
            tile[0][c4 + 3u][v] = h3;
            tile[1][c4][v] = l0;
            tile[1][c4 + 1u][v] = l1;
            tile[1][c4 + 2u][v] = l2;
            tile[1][c4 + 3u][v] = l3;
        } else {
            tile[0][c4][v] = 0u;
            tile[0][c4 + 1u][v] = 0u;
            tile[0][c4 + 2u][v] = 0u;
            tile[0][c4 + 3u][v] = 0u;
            tile[1][c4][v] = 0u;
            tile[1][c4 + 1u][v] = 0u;
            tile[1][c4 + 2u][v] = 0u;
            tile[1][c4 + 3u][v] = 0u;
        }
    }
    __syncthreads();

    // 32 cols x 8 uint4s (64 halfs) = 256 uint4s -> 1 uint4 per piece per thread.
    unsigned int c = tid >> 3;
    unsigned int v8 = (tid & 7u) << 3;
    if (c0 + c < cols) {
        size_t at = ((size_t)group * cols + c0 + c) * BFT_GROUP + v8;
        *reinterpret_cast<uint4*>(packed + at) = *reinterpret_cast<const uint4*>(&tile[0][c][v8]);
        *reinterpret_cast<uint4*>(packed + block + at) = *reinterpret_cast<const uint4*>(&tile[1][c][v8]);
    }
}

extern "C" __global__ void bf16_tiles(const unsigned short* w, const unsigned short* packed, float* y,
                                      unsigned int rows, unsigned int cols, unsigned int n) {
    using namespace nvcuda;
    // The block's rows of weights, the step's vectors in both pieces, and after them the
    // sums, which fit in the space the weights no longer need once the last step is read.
    __shared__ __align__(32) unsigned char smem[BFT_SMEM];
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* Bs = As + BFT_AS;
    unsigned int lane = threadIdx.x % 32;
    unsigned int warp = threadIdx.x / 32;
    // Each warp takes 32 rows by 32 vectors, so the block's eight are four by two.
    unsigned int warp_row = warp / 2, warp_col = warp % 2;
    unsigned int tiles = (rows + BFT_BM - 1) / BFT_BM;
    unsigned int row_tile = blockIdx.x % tiles;
    unsigned int group = blockIdx.x / tiles;
    // The same for every thread of a block, so a block leaves or stays as one.
    if (group >= (n + BFT_GROUP - 1) / BFT_GROUP) return;
    unsigned int first_row = row_tile * BFT_BM;
    unsigned long long block = (unsigned long long)((n + BFT_GROUP - 1) / BFT_GROUP) * cols * BFT_GROUP;
    const __nv_bfloat16* weights = reinterpret_cast<const __nv_bfloat16*>(w);
    const __nv_bfloat16* xin =
        reinterpret_cast<const __nv_bfloat16*>(packed) + (size_t)group * cols * BFT_GROUP;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) wmma::fill_fragment(acc[s][t], 0.0f);

    for (unsigned int c = 0; c < cols; c += BFT_BK) {
        // The block's rows of weights: 128 rows of 32 columns, 8 halfs (16 bytes) a load.
        // A row past the last, and a column past the last, are zero: a last step is short.
        for (int i = 0; i < 2; ++i) {
            unsigned int at = threadIdx.x + i * 256;
            unsigned int row = at / 4, seg = at % 4;
            unsigned int column = c + seg * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (first_row + row < rows && column + 8 <= cols)
                v = *reinterpret_cast<const uint4*>(weights + (size_t)(first_row + row) * cols + column);
            *reinterpret_cast<uint4*>(As + row * (BFT_BK + BFT_APAD) + seg * 8) = v;
        }
        // The group's vectors in both pieces: 32 columns of 64 vectors, 8 vectors a load. A
        // vector past the last is zero in the packed form already.
        for (int i = 0; i < 2; ++i) {
            unsigned int at = threadIdx.x + i * 256;
            unsigned int row = at / 16, rest = at % 16;
            unsigned int piece = rest / 8, seg = rest % 8;
            unsigned int column = c + row;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (column < cols)
                v = *reinterpret_cast<const uint4*>(xin + piece * block + (size_t)column * BFT_GROUP + seg * 8);
            *reinterpret_cast<uint4*>(Bs + ((size_t)piece * BFT_BK + row) * BFT_BROW + seg * 8) = v;
        }
        __syncthreads();
        // Two steps of 16 columns, and both pieces of each; every lane of a warp runs all
        // sixteen products.
        for (unsigned int k = 0; k < BFT_BK; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a[2];
            for (int s = 0; s < 2; ++s)
                wmma::load_matrix_sync(
                    a[s], As + (warp_row * 32 + s * 16) * (BFT_BK + BFT_APAD) + k, BFT_BK + BFT_APAD);
            for (unsigned int piece = 0; piece < 2; ++piece) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b[2];
                for (int t = 0; t < 2; ++t)
                    wmma::load_matrix_sync(
                        b[t], Bs + ((size_t)piece * BFT_BK + k) * BFT_BROW + warp_col * 32 + t * 16, BFT_BROW);
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) wmma::mma_sync(acc[s][t], a[s], b[t], acc[s][t]);
            }
        }
        __syncthreads();
    }

    // Each warp's four tiles go through its own 16 by 16 floats, stored with the vector as the
    // leading dimension so that a warp's stores are consecutive: the sixteen rows of one vector
    // are 64 bytes, and two vectors go out with each instruction.
    float* mine = reinterpret_cast<float*>(smem) + warp * 256;
    for (int s = 0; s < 2; ++s) {
        for (int t = 0; t < 2; ++t) {
            wmma::store_matrix_sync(mine, acc[s][t], 16, wmma::mem_col_major);
            __syncwarp();
            for (unsigned int i = 0; i < 8; ++i) {
                unsigned int at = lane + i * 32;
                unsigned int v = at / 16, r = at % 16;
                unsigned long long vector = (unsigned long long)group * BFT_GROUP + warp_col * 32 + t * 16 + v;
                unsigned int row = first_row + warp_row * 32 + s * 16 + r;
                if (vector < n && row < rows) y[vector * rows + row] = mine[at];
            }
            __syncwarp();
        }
    }
}

// Two-stage `cp.async` pipelined BF16 tensor-core matmul covering 64 rows by 128 vectors (two
// consecutive 64-vector packed groups from `bf16_pack`) per CTA with `BK = 32`. Each of the 8
// warps computes a 32x32 tile (`2` M-tiles of 16 by `4` N-tiles of 8) using `ldmatrix` and
// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, then flushes coalesced `float4` outputs
// through shared memory (reusing the stage buffer).
//
// `PIECES == 2` sums both BF16 pieces (17-bit inputs, matching `bf16_tiles`); `PIECES == 1` uses
// only the primary rounded BF16 piece (`bf16_tiles_g128_1p`).
// Static shared memory (2 stages, PIECES=2): 2 * (64 * 40 + 4 * 32 * 72) * 2 = 47,104 bytes (< 48 KB).
#define BFT128_BM 64
#define BFT128_BK 32
#define BFT128_APAD 8
#define BFT128_ASTRIDE (BFT128_BK + BFT128_APAD)
#define BFT128_BROW 72
#define BFT128_AS (BFT128_BM * BFT128_ASTRIDE)
#define BFT128_EPI_STRIDE 68

__device__ __forceinline__ void bft_cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void bft_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void bft_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

__device__ __forceinline__ void bft_ldmatrix_x4(unsigned int& r0, unsigned int& r1, unsigned int& r2,
                                                unsigned int& r3, const void* smem_ptr) {
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void bft_ldmatrix_x4_trans(unsigned int& r0, unsigned int& r1, unsigned int& r2,
                                                      unsigned int& r3, const void* smem_ptr) {
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void bft_mma_m16n8k16(float& d0, float& d1, float& d2, float& d3, unsigned int a0,
                                                 unsigned int a1, unsigned int a2, unsigned int a3, unsigned int b0,
                                                 unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int PIECES>
__device__ __forceinline__ void bf16_tiles_g128_impl(const unsigned short* w, const unsigned short* packed, float* y,
                                                     unsigned int rows, unsigned int cols, unsigned int n) {
    constexpr size_t BS_HALFS = (size_t)(2 * PIECES) * BFT128_BK * BFT128_BROW;
    constexpr size_t STAGE_HALFS = BFT128_AS + BS_HALFS;
    __shared__ __align__(32) unsigned short smem[2 * STAGE_HALFS];

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    // 8 warps = 2 row-warps (32 rows each) * 4 col-warps (32 vectors each across 2 64-vector groups).
    unsigned int warp_row = warp >> 2;
    unsigned int warp_col = warp & 3u;
    unsigned int warp_grp = warp_col >> 1;
    unsigned int warp_sub = warp_col & 1u;

    unsigned int row_tiles = (rows + BFT128_BM - 1u) / BFT128_BM;
    unsigned int num_groups = (n + BFT_GROUP - 1u) / BFT_GROUP;
    unsigned int num_g128 = (num_groups + 1u) >> 1;
    // Swizzle block order in 8-row-tile bands so both A and B stay hot in L2 cache.
    unsigned int band = 8u;
    unsigned int blocks_per_band = band * num_g128;
    unsigned int band_idx = blockIdx.x / blocks_per_band;
    unsigned int in_band = blockIdx.x % blocks_per_band;
    unsigned int r_start = band_idx * band;
    unsigned int r_len = (row_tiles - r_start < band) ? (row_tiles - r_start) : band;
    unsigned int row_tile = r_start + (in_band % r_len);
    unsigned int block_g128 = in_band / r_len;
    if (block_g128 >= num_g128) return;

    unsigned int first_row = row_tile * BFT128_BM;
    unsigned int group0 = block_g128 * 2u;
    unsigned long long block = (unsigned long long)num_groups * cols * BFT_GROUP;
    unsigned int steps = (cols + BFT128_BK - 1u) / BFT128_BK;

    // Precompute thread-invariant indices for the cooperative A and B tile copies.
    unsigned int a_row = tid >> 2;
    unsigned int a_seg = tid & 3u;
    bool a_row_valid = (first_row + a_row) < rows;

    auto issue_stage = [&](unsigned int stage, unsigned int c) {
        unsigned short* As = smem + (size_t)stage * STAGE_HALFS;
        unsigned short* Bs = As + BFT128_AS;

        // 64 rows * 32 halfs = 256 16-byte copies -> 1 cp.async per thread.
        unsigned int a_col = c + a_seg * 8u;
        bool a_pred = a_row_valid && (a_col + 8u <= cols);
        const unsigned short* a_src = a_pred ? (w + (size_t)(first_row + a_row) * cols + a_col) : w;
        bft_cp_async_16(As + a_row * BFT128_ASTRIDE + a_seg * 8u, a_src, a_pred);

        // 2 groups * PIECES * 32 cols * 64 vectors = 512 * PIECES 16-byte copies.
#pragma unroll
        for (int i = 0; i < 2 * PIECES; ++i) {
            unsigned int at = tid + (unsigned int)i * 256u;
            unsigned int grp, piece, k_row, seg;
            if (PIECES == 2) {
                grp = at >> 9;
                unsigned int rem = at & 511u;
                k_row = rem >> 4;
                unsigned int rest = rem & 15u;
                piece = rest >> 3;
                seg = rest & 7u;
            } else {
                grp = at >> 8;
                unsigned int rem = at & 255u;
                k_row = rem >> 3;
                piece = 0u;
                seg = rem & 7u;
            }
            unsigned int column = c + k_row;
            unsigned int g = group0 + grp;
            bool b_pred = (g < num_groups) && (column < cols);
            const unsigned short* b_src =
                b_pred ? (packed + (size_t)piece * block + ((size_t)g * cols + column) * BFT_GROUP + seg * 8u) : packed;
            bft_cp_async_16(
                Bs + (((size_t)grp * (unsigned int)PIECES + piece) * BFT128_BK + k_row) * BFT128_BROW + seg * 8u,
                b_src, b_pred);
        }
        bft_cp_async_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[s][nt][0] = 0.0f;
            acc[s][nt][1] = 0.0f;
            acc[s][nt][2] = 0.0f;
            acc[s][nt][3] = 0.0f;
        }
    }

    unsigned int ld_row = lane & 15u;
    unsigned int ld_col8 = (lane >> 4) * 8u;

    // Prologue: prefetch step 0 into stage 0.
    issue_stage(0u, 0u);

    for (unsigned int step = 0u; step < steps; ++step) {
        unsigned int cur = step & 1u;
        if (step + 1u < steps) {
            issue_stage(cur ^ 1u, (step + 1u) * BFT128_BK);
            bft_cp_async_wait<1>();
        } else {
            bft_cp_async_wait<0>();
        }
        __syncthreads();

        const unsigned short* As = smem + (size_t)cur * STAGE_HALFS;
        const unsigned short* Bs = As + BFT128_AS;

#pragma unroll
        for (unsigned int k = 0u; k < BFT128_BK; k += 16u) {
            unsigned int a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                unsigned int mr = warp_row * 32u + (unsigned int)s * 16u + ld_row;
                bft_ldmatrix_x4(a0[s], a1[s], a2[s], a3[s], As + mr * BFT128_ASTRIDE + k + ld_col8);
            }
#pragma unroll
            for (unsigned int piece = 0u; piece < (unsigned int)PIECES; ++piece) {
                const unsigned short* b_base =
                    Bs + (((size_t)warp_grp * (unsigned int)PIECES + piece) * BFT128_BK + k) * BFT128_BROW
                    + warp_sub * 32u;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    unsigned int b0, b1, b2, b3;
                    bft_ldmatrix_x4_trans(b0, b1, b2, b3, b_base + ld_row * BFT128_BROW + (unsigned int)t * 16u + ld_col8);
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        bft_mma_m16n8k16(acc[s][2 * t][0], acc[s][2 * t][1], acc[s][2 * t][2], acc[s][2 * t][3], a0[s],
                                         a1[s], a2[s], a3[s], b0, b1);
                        bft_mma_m16n8k16(acc[s][2 * t + 1][0], acc[s][2 * t + 1][1], acc[s][2 * t + 1][2],
                                         acc[s][2 * t + 1][3], a0[s], a1[s], a2[s], a3[s], b2, b3);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Coalesced float4 shared-memory epilogue: 64 vectors x 68 floats = 17,408 B per group
    // (fits inside both PIECES=1 28.6 KB and PIECES=2 47.1 KB stage buffers).
    float (*epi)[BFT128_EPI_STRIDE] = reinterpret_cast<float (*)[BFT128_EPI_STRIDE]>(smem);
    unsigned int group = lane >> 2;
    unsigned int tin = lane & 3u;
    bool vec4_ok = ((rows & 3u) == 0u) && (((size_t)y & 15u) == 0u) && (first_row + BFT128_BM <= rows);

    for (unsigned int grp = 0u; grp < 2u; ++grp) {
        unsigned int g = group0 + grp;
        if (g >= num_groups) break;
        if (warp_grp == grp) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                unsigned int r0 = warp_row * 32u + (unsigned int)s * 16u + group;
                unsigned int r1 = r0 + 8u;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    unsigned int lv0 = warp_sub * 32u + (unsigned int)nt * 8u + tin * 2u;
                    unsigned int lv1 = lv0 + 1u;
                    epi[lv0][r0] = acc[s][nt][0];
                    epi[lv0][r1] = acc[s][nt][2];
                    epi[lv1][r0] = acc[s][nt][1];
                    epi[lv1][r1] = acc[s][nt][3];
                }
            }
        }
        __syncthreads();

        if (vec4_ok) {
            // 64 vectors x 16 float4s (64 floats) = 1024 float4s -> 4 float4s/thread, 100% coalesced.
            unsigned int r4 = (tid & 15u) << 2;
            unsigned int row_out = first_row + r4;
#pragma unroll
            for (unsigned int pass = 0u; pass < 4u; ++pass) {
                unsigned int lv = (tid >> 4) + pass * 16u;
                unsigned long long vec = (unsigned long long)g * BFT_GROUP + lv;
                if (vec < n) {
                    *reinterpret_cast<float4*>(y + vec * rows + row_out) =
                        *reinterpret_cast<const float4*>(&epi[lv][r4]);
                }
            }
        } else {
            unsigned int lr = tid & 63u;
            unsigned int row_out = first_row + lr;
            if (row_out < rows) {
                for (unsigned int lv = tid >> 6; lv < BFT_GROUP; lv += 4u) {
                    unsigned long long vec = (unsigned long long)g * BFT_GROUP + lv;
                    if (vec < n) {
                        y[vec * rows + row_out] = epi[lv][lr];
                    }
                }
            }
        }
        if (grp == 0u) __syncthreads();
    }
}

extern "C" __global__ void bf16_tiles_g128(const unsigned short* w, const unsigned short* packed, float* y,
                                           unsigned int rows, unsigned int cols, unsigned int n) {
    bf16_tiles_g128_impl<2>(w, packed, y, rows, cols, n);
}

extern "C" __global__ void bf16_tiles_g128_1p(const unsigned short* w, const unsigned short* packed, float* y,
                                              unsigned int rows, unsigned int cols, unsigned int n) {
    bf16_tiles_g128_impl<1>(w, packed, y, rows, cols, n);
}

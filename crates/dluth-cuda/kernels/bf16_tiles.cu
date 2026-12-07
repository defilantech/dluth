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

// BF16 tensor-core matmul covering 64 rows by 128 vectors (two consecutive 64-vector packed
// groups from `bf16_pack`) per CTA with `BK = 32`. Each of the 8 warps keeps a 32x32 tile
// (`acc[2][2]`, matching `bf16_tiles`'s ~80-register footprint and occupancy) while sharing
// every 64-row weight tile across 128 vectors, halving weight DRAM reads for `n > 64` with
// identical two-piece BF16 arithmetic.
// Static shared memory: (64 * 40 + 4 * 32 * 80) * 2 = 25,600 bytes (< 48 KB).
#define BFT128_BM 64
#define BFT128_BK 32
#define BFT128_APAD 8
#define BFT128_ASTRIDE (BFT128_BK + BFT128_APAD)
#define BFT128_BROW 80
#define BFT128_AS (BFT128_BM * BFT128_ASTRIDE)
#define BFT128_BS (4 * BFT128_BK * BFT128_BROW)
#define BFT128_SMEM ((BFT128_AS + BFT128_BS) * 2)

extern "C" __global__ void bf16_tiles_g128(const unsigned short* w, const unsigned short* packed, float* y,
                                           unsigned int rows, unsigned int cols, unsigned int n) {
    using namespace nvcuda;
    __shared__ __align__(32) unsigned char smem[BFT128_SMEM];
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* Bs = As + BFT128_AS;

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
    unsigned int row_tile = blockIdx.x % row_tiles;
    unsigned int block_g128 = blockIdx.x / row_tiles;
    if (block_g128 >= num_g128) return;

    unsigned int first_row = row_tile * BFT128_BM;
    unsigned int group0 = block_g128 * 2u;
    unsigned long long block = (unsigned long long)num_groups * cols * BFT_GROUP;
    const __nv_bfloat16* weights = reinterpret_cast<const __nv_bfloat16*>(w);
    const __nv_bfloat16* packed_bf = reinterpret_cast<const __nv_bfloat16*>(packed);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int t = 0; t < 2; ++t) wmma::fill_fragment(acc[s][t], 0.0f);
    }

    for (unsigned int c = 0u; c < cols; c += BFT128_BK) {
        // 64 rows * 32 halfs = 256 16-byte loads -> 1 load per thread.
        {
            unsigned int row = tid >> 2;
            unsigned int seg = tid & 3u;
            unsigned int column = c + seg * 8u;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (first_row + row < rows && column + 8u <= cols)
                v = *reinterpret_cast<const uint4*>(weights + (size_t)(first_row + row) * cols + column);
            *reinterpret_cast<uint4*>(As + row * BFT128_ASTRIDE + seg * 8u) = v;
        }
        // 2 groups * 2 pieces * 32 cols * 64 vectors = 1024 16-byte loads -> 4 loads per thread.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int at = tid + (unsigned int)i * 256u;
            unsigned int grp = at >> 9;
            unsigned int rem = at & 511u;
            unsigned int k_row = rem >> 4;
            unsigned int rest = rem & 15u;
            unsigned int piece = rest >> 3;
            unsigned int seg = rest & 7u;
            unsigned int column = c + k_row;
            unsigned int g = group0 + grp;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (g < num_groups && column < cols)
                v = *reinterpret_cast<const uint4*>(
                    packed_bf + (size_t)piece * block + ((size_t)g * cols + column) * BFT_GROUP + seg * 8u);
            *reinterpret_cast<uint4*>(
                Bs + (((size_t)grp * 2u + piece) * BFT128_BK + k_row) * BFT128_BROW + seg * 8u) = v;
        }
        __syncthreads();

#pragma unroll
        for (unsigned int k = 0u; k < BFT128_BK; k += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a[2];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                wmma::load_matrix_sync(
                    a[s], As + (warp_row * 32u + (unsigned int)s * 16u) * BFT128_ASTRIDE + k, BFT128_ASTRIDE);
            }
#pragma unroll
            for (unsigned int piece = 0u; piece < 2u; ++piece) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b[2];
                __nv_bfloat16* b_base =
                    Bs + (((size_t)warp_grp * 2u + piece) * BFT128_BK + k) * BFT128_BROW + warp_sub * 32u;
#pragma unroll
                for (int t = 0; t < 2; ++t) wmma::load_matrix_sync(b[t], b_base + (unsigned int)t * 16u, BFT128_BROW);
#pragma unroll
                for (int s = 0; s < 2; ++s) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) wmma::mma_sync(acc[s][t], a[s], b[t], acc[s][t]);
                }
            }
        }
        __syncthreads();
    }

    float* mine = reinterpret_cast<float*>(smem) + warp * 256u;
    unsigned int my_group = group0 + warp_grp;
    if (my_group < num_groups) {
        for (int s = 0; s < 2; ++s) {
            for (int t = 0; t < 2; ++t) {
                wmma::store_matrix_sync(mine, acc[s][t], 16, wmma::mem_col_major);
                __syncwarp();
#pragma unroll
                for (unsigned int i = 0; i < 8u; ++i) {
                    unsigned int at = lane + i * 32u;
                    unsigned int v = at >> 4;
                    unsigned int r = at & 15u;
                    unsigned long long vector =
                        (unsigned long long)my_group * BFT_GROUP + warp_sub * 32u + (unsigned int)t * 16u + v;
                    unsigned int row = first_row + warp_row * 32u + (unsigned int)s * 16u + r;
                    if (vector < n && row < rows) y[vector * rows + row] = mine[at];
                }
                __syncwarp();
            }
        }
    }
}

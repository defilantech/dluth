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
//   * An input goes in as three BF16 values that add up to it exactly: the BF16 nearest to
//     it, the BF16 nearest to what that left over, and what is left then. A float has 24
//     significant bits and a BF16 has 8, and rounding to nearest leaves at most 16 and then
//     at most 8, so the third piece is exact. All three are multiplied and added into the
//     same sums. A product of two BF16 values has 16 significant bits, which a float holds
//     exactly, so what differs from matmat_bf16.cu is only the order of the additions.
//     One exception, measured: the tensor cores count a value too small to be an ordinary
//     float (below about 1.2e-38) as zero, so an input that small, or a piece that small
//     of a larger input, is lost. What is lost is less than the smallest ordinary float.
//     And an input beyond the largest BF16 (about 3.39e38) may come out as an infinity:
//     its pieces add up to it, but the first two alone can exceed the largest float.
//
// Two steps. bf16_pack writes the inputs as their pieces, in groups of BFT_VECTORS vectors,
// zero for a vector past the last:
//     packed[group][c][piece * BFT_VECTORS + v] = piece of x[group * BFT_VECTORS + v][c]
// Then one warp per (group, BFT_STRIPS strips of 16 rows) walks its rows 16 columns at a
// time. What limits a tensor-core kernel is not the arithmetic but getting the tiles to it:
// measured on a GB10 with one strip to a warp, every product waited for a tile of inputs to
// be loaded and the kernel made 3.9 trillion multiply-adds a second; with four strips to a
// warp each loaded tile of inputs is used four times, and it made 11. The instructions are
// NVIDIA's documented warp matrix functions (mma.h, CUDA C++ Programming Guide).
//
// cols is a multiple of 16. rows and the number of vectors are anything from 1: a last
// strip of fewer than 16 rows is read through a tile in shared memory, with zeros for the
// rows it lacks. `w` and `packed` are 32-byte aligned, as the warp matrix functions ask of
// the memory they load from; a row of `w` is a multiple of 32 bytes because cols is a
// multiple of 16.
// CPU reference: dluth_kernels::cpu::matvec_bf16, once per vector.
#include <mma.h>
#include <cuda_bf16.h>

// Vectors to a group, strips of 16 rows to a warp, pieces to an input, warps to a block.
#define BFT_VECTORS 32
#define BFT_STRIPS 4
#define BFT_PIECES 3
#define BFT_WARPS 8

// The BF16 nearest to a float, ties to even, as the host's f32_to_bf16 has it, but for one
// case: a finite float beyond the largest BF16 gives the largest, not infinity, so that the
// pieces after it can carry the rest.
__device__ __forceinline__ unsigned short bf16_nearest(float f) {
    unsigned int u = __float_as_uint(f);
    // Something that is not a number stays so; rounding could otherwise make it infinite.
    if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x0040u);
    unsigned int r = u + 0x7fffu + ((u >> 16) & 1u);
    if ((r & 0x7f800000u) == 0x7f800000u && (u & 0x7f800000u) != 0x7f800000u)
        return (unsigned short)(((u >> 16) & 0x8000u) | 0x7f7fu);
    return (unsigned short)(r >> 16);
}

// Writes `f` as BFT_PIECES BF16 values that add up to it, `stride` apart. Each subtraction
// is exact: what a rounding leaves over is itself a float. An infinity is its first piece
// alone.
__device__ __forceinline__ void bf16_pieces(float f, unsigned short* out, unsigned int stride) {
    float left = f;
    for (int p = 0; p < BFT_PIECES; ++p) {
        unsigned short near = bf16_nearest(left);
        out[(size_t)p * stride] = near;
        float taken = __uint_as_float((unsigned int)near << 16);
        left = (taken - taken == 0.0f || left != left) ? left - taken : 0.0f;
    }
}

extern "C" __global__ void bf16_pack(const float* x, unsigned short* packed, unsigned int cols, unsigned int n) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long group = index / cols;
    unsigned int c = (unsigned int)(index % cols);
    if (group >= (n + BFT_VECTORS - 1) / BFT_VECTORS) return;
    unsigned short* out = packed + (group * cols + c) * (BFT_PIECES * BFT_VECTORS);
    for (unsigned int v = 0; v < BFT_VECTORS; ++v) {
        unsigned long long vector = group * BFT_VECTORS + v;
        bf16_pieces(vector < n ? x[vector * cols + c] : 0.0f, out + v, BFT_VECTORS);
    }
}

extern "C" __global__ void bf16_tiles(const unsigned short* w, const unsigned short* packed, float* y,
                                      unsigned int rows, unsigned int cols, unsigned int n) {
    using namespace nvcuda;
    // Room for 16 by 16 floats per warp: for a last strip's rows on the way in, and for the
    // sums on the way out.
    __shared__ __align__(32) float spare[BFT_WARPS][256];
    unsigned int lane = threadIdx.x % 32;
    float* mine = spare[threadIdx.x / 32];
    unsigned long long warp = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    unsigned int strips = (rows + 15) / 16;
    unsigned int sets = (strips + BFT_STRIPS - 1) / BFT_STRIPS;
    unsigned long long group = warp / sets;
    // The same for every lane of a warp, so a warp leaves or stays as one.
    if (group >= (n + BFT_VECTORS - 1) / BFT_VECTORS) return;
    unsigned int first_row = (unsigned int)(warp % sets) * (BFT_STRIPS * 16);
    const __nv_bfloat16* weights = reinterpret_cast<const __nv_bfloat16*>(w);
    const __nv_bfloat16* xin =
        reinterpret_cast<const __nv_bfloat16*>(packed) + group * cols * (BFT_PIECES * BFT_VECTORS);
    unsigned int r = lane / 2, half = lane % 2;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[BFT_STRIPS][BFT_VECTORS / 16];
    for (int s = 0; s < BFT_STRIPS; ++s)
        for (int t = 0; t < BFT_VECTORS / 16; ++t) wmma::fill_fragment(acc[s][t], 0.0f);
    for (unsigned int c = 0; c < cols; c += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a[BFT_STRIPS];
        for (int s = 0; s < BFT_STRIPS; ++s) {
            unsigned int row = first_row + s * 16;
            if (row + 16 <= rows) {
                wmma::load_matrix_sync(a[s], weights + (size_t)row * cols + c, cols);
            } else if (row < rows) {
                // Fewer than 16 rows are left: each lane copies half of one row's 16
                // weights, or zeros for a row past the last.
                unsigned short* tile = reinterpret_cast<unsigned short*>(mine);
                for (unsigned int i = 0; i < 8; ++i)
                    tile[r * 16 + half * 8 + i] = row + r < rows ? w[(size_t)(row + r) * cols + c + half * 8 + i] : 0;
                __syncwarp();
                wmma::load_matrix_sync(a[s], reinterpret_cast<const __nv_bfloat16*>(tile), 16);
                __syncwarp();
            } else {
                wmma::fill_fragment(a[s], __float2bfloat16(0.0f));
            }
        }
        const __nv_bfloat16* xb = xin + (size_t)c * (BFT_PIECES * BFT_VECTORS);
        for (int t = 0; t < BFT_PIECES * (BFT_VECTORS / 16); ++t) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
            wmma::load_matrix_sync(b, xb + t * 16, BFT_PIECES * BFT_VECTORS);
            for (int s = 0; s < BFT_STRIPS; ++s) {
                int to = t % (BFT_VECTORS / 16);
                wmma::mma_sync(acc[s][to], a[s], b, acc[s][to]);
            }
        }
    }
    // Each lane writes half of one row of each tile: eight vectors' sums for that row.
    for (int s = 0; s < BFT_STRIPS; ++s) {
        unsigned int row = first_row + s * 16 + r;
        for (int t = 0; t < BFT_VECTORS / 16; ++t) {
            wmma::store_matrix_sync(mine, acc[s][t], 16, wmma::mem_row_major);
            __syncwarp();
            for (unsigned int i = 0; i < 8; ++i) {
                unsigned int in_tile = half * 8 + i;
                unsigned long long vector = group * BFT_VECTORS + t * 16 + in_tile;
                if (row < rows && vector < n) y[vector * rows + row] = mine[r * 16 + in_tile];
            }
            __syncwarp();
        }
    }
}

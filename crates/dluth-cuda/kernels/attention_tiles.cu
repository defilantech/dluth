// Attention's scores and its weighted sums for a batch of query tokens, on the tensor
// cores. The kernels that take the inputs as they are (attention.cu) compute one score, or
// one output element, with a thread walking the whole length of a product; these compute a
// 16 by 16 tile of them with the warp matrix functions, which is what makes reading a long
// prompt pay.
//
// A tile is absolute positions, not distances: the keys of a tile are shared by all 16
// queries, and the score of query b for the token at position p belongs at entry `at_b - p`
// of that query's run, `at_b` being its own position. A query sees the entries below its
// `seen` (tokens_seen), the sink's score at `seen`, and nothing else; every other entry of
// the run is left as it was, so a tile that reaches outside a query's view writes nothing
// for it.
//
// Both operands of each product go in as BF16_PIECES pieces that add up to them exactly, and
// every pair of pieces is multiplied, so the sums differ from the CPU reference's only in
// the order of the additions (see bf16_tiles.cu). The accumulation is in 32-bit floats, as
// the warp matrix functions require of BF16 operands.
//
// CPU reference: sinkattn::attend and sinkattn::distance_profile, per query and head.
// The scores are what attention.cu's attn_scores computes; the sums are what attn_values
// computes. Both paths are held to the same tests and the same bar.
#include <mma.h>
#include <cuda_bf16.h>
#include "common.cuh"

// Warps to a block, each computing one tile at a time: the scores' warps take a key tile
// each, the sums' warps share one output tile and split its key tiles between them.
#define AT_WARPS 4
#define AV_WARPS 8

// A 16 by 16 tile of one piece of one operand, and the sums of a tile on the way out.
#define AT_TILE 256

// The scores of a batch of query tokens, the first at position `pos`, whose keys are already
// in the history. The tokens any query of the batch sees are `span` of them, from `start`.
// Each (query, head) has a run of `stride` floats in `weights`: entry d is the score of the
// token d steps back, entry `seen` the head's sink score, and no other entry is written.
// One block per (head, group of AT_WARPS key tiles); the block's query tile is split into
// pieces once per 16 columns of the head and serves every warp of the block.
extern "C" __global__ void attn_scores_tiles(const float* q, const float* keys, const float* rel,
                                             const float* table, const float* sinks, float* weights,
                                             unsigned int heads, unsigned int kv_heads, unsigned int dim,
                                             unsigned int rel_dim, unsigned int reach, float scale,
                                             unsigned long long pos, unsigned long long window,
                                             unsigned long long cap, unsigned long long stride,
                                             unsigned int batch, unsigned long long start,
                                             unsigned long long span) {
    using namespace nvcuda;
    __shared__ __align__(32) unsigned short qpieces[BF16_PIECES][16][16];
    __shared__ __align__(32) unsigned short kpieces[AT_WARPS][BF16_PIECES][16][16];
    __shared__ __align__(32) float sums[AT_WARPS][16][16];

    unsigned int lane = threadIdx.x % 32;
    unsigned int warp = threadIdx.x / 32;
    unsigned long long tiles = (span + 15) / 16;
    unsigned long long groups = (tiles + AT_WARPS - 1) / AT_WARPS;
    unsigned int h = blockIdx.x / groups;
    unsigned int group = blockIdx.x % groups;
    unsigned long long tile = (unsigned long long)group * AT_WARPS + warp;
    // The same for every lane of a warp, so a warp leaves or stays as one.
    bool live = tile < tiles;
    unsigned int kv = h / (heads / kv_heads);
    const float* qh = q + (size_t)h * dim;
    const float* kh = keys + (size_t)kv * dim;

    // The sink is one entry per run, written once, by the first warp of each head's
    // first-group block: every warp that ran this would write the same address.
    if (group == 0 && warp == 0 && lane < batch) {
        unsigned long long at = pos + lane;
        weights[((unsigned long long)lane * heads + h) * stride + tokens_seen(at, window)] = sinks[lane * heads + h];
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    unsigned int chunks = (dim + 15) / 16;
    for (unsigned int c = 0; c < chunks; ++c) {
        // The batch's queries for this chunk of the head: zero past the last query and past
        // the head's own columns.
        for (unsigned int i = threadIdx.x; i < AT_TILE; i += blockDim.x) {
            unsigned int row = i / 16, col = i % 16;
            unsigned int d = c * 16 + col;
            float x = (row < batch && d < dim) ? qh[(size_t)row * heads * dim + d] : 0.0f;
            bf16_pieces(x, &qpieces[0][0][0] + row * 16 + col, AT_TILE);
        }
        __syncthreads();
        if (live) {
            // This warp's 16 keys for the chunk, read from their rows of the history.
            for (unsigned int i = lane; i < AT_TILE; i += 32) {
                unsigned int row = i / 16, col = i % 16;
                unsigned long long j = tile * 16 + row;
                unsigned int d = c * 16 + col;
                float x = 0.0f;
                if (j < span && d < dim) x = kh[((start + j) % cap) * kv_heads * dim + d];
                bf16_pieces(x, &kpieces[warp][0][0][0] + row * 16 + col, AT_TILE);
            }
            __syncwarp();
            for (int p = 0; p < BF16_PIECES; ++p) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::load_matrix_sync(a, reinterpret_cast<const __nv_bfloat16*>(&qpieces[p][0][0]), 16);
                for (int r = 0; r < BF16_PIECES; ++r) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
                    wmma::load_matrix_sync(
                        b, reinterpret_cast<const __nv_bfloat16*>(&kpieces[warp][r][0][0]), 16);
                    wmma::mma_sync(acc, a, b, acc);
                }
            }
        }
        __syncthreads();
    }

    if (!live) return;
    // Each lane writes half of one row of the tile: the scores its query sees, scaled, with
    // the relative-position term for the distances the table reaches.
    wmma::store_matrix_sync(&sums[warp][0][0], acc, 16, wmma::mem_row_major);
    __syncwarp();
    unsigned int row = lane / 2, half = lane % 2;
    if (row < batch) {
        unsigned long long at = pos + row;
        unsigned long long seen = tokens_seen(at, window);
        float* run = weights + ((unsigned long long)row * heads + h) * stride;
        const float* my_rel = rel + ((size_t)row * heads + h) * rel_dim;
        for (unsigned int i = 0; i < 8; ++i) {
            unsigned int in_tile = half * 8 + i;
            unsigned long long j = tile * 16 + in_tile;
            unsigned long long p = start + j;
            if (p > at) continue;
            unsigned long long d = at - p;
            if (d >= seen) continue;
            float v = sums[warp][row][in_tile] * scale;
            if (d < reach)
                for (unsigned int k = 0; k < rel_dim; ++k) v += my_rel[k] * table[(size_t)k * reach + d];
            run[d] = v;
        }
    }
    __syncwarp();
}

// The weighted sums of the values for a batch of query tokens, the first at position `pos`:
// out[query][e] is the sum over the tokens that query sees of its weight times the value's
// element, the weights being what attn_softmax left in `weights` (entry d is the token d
// steps back; the sink has no value). The tokens any query of the batch sees are `span` of
// them, from `start`. One block per (head, group of AT_WARPS tiles of 16 columns of the
// head), each warp summing every key tile into one 16 by 16 tile of the output.
extern "C" __global__ void attn_values_tiles(const float* weights, const float* values, float* out,
                                             unsigned int heads, unsigned int kv_heads, unsigned int dim,
                                             unsigned long long pos, unsigned long long window,
                                             unsigned long long cap, unsigned long long stride,
                                             unsigned int batch, unsigned long long start,
                                             unsigned long long span) {
    using namespace nvcuda;
    __shared__ __align__(32) unsigned short apieces[AV_WARPS][BF16_PIECES][16][16];
    __shared__ __align__(32) unsigned short vpieces[AV_WARPS][BF16_PIECES][16][16];
    __shared__ __align__(32) float sums[AV_WARPS][16][16];

    unsigned int lane = threadIdx.x % 32;
    unsigned int warp = threadIdx.x / 32;
    unsigned long long dtiles = (dim + 15) / 16;
    unsigned int h = blockIdx.x / dtiles;
    unsigned long long dtile = blockIdx.x % dtiles;
    unsigned int kv = h / (heads / kv_heads);
    const float* vh = values + (size_t)kv * dim;
    unsigned long long tiles = (span + 15) / 16;

    // The block's warps split the key tiles between them, each summing every AV_WARPS-th.
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (unsigned long long t = warp; t < tiles; t += AV_WARPS) {
        // The weights of this tile: a query's weight for each key it sees, zero for a key it
        // does not (a future token, or one past its window).
        for (unsigned int i = lane; i < AT_TILE; i += 32) {
            unsigned int row = i / 16, col = i % 16;
            float x = 0.0f;
            if (row < batch) {
                unsigned long long at = pos + row;
                unsigned long long seen = tokens_seen(at, window);
                unsigned long long p = start + t * 16 + col;
                if (p <= at) {
                    unsigned long long d = at - p;
                    if (d < seen) x = weights[((unsigned long long)row * heads + h) * stride + d];
                }
            }
            bf16_pieces(x, &apieces[warp][0][0][0] + row * 16 + col, AT_TILE);
        }
        // The values of this tile, in this group of 16 columns of the head.
        for (unsigned int i = lane; i < AT_TILE; i += 32) {
            unsigned int row = i / 16, col = i % 16;
            unsigned long long j = t * 16 + row;
            unsigned int d = (unsigned int)(dtile * 16) + col;
            float x = 0.0f;
            if (j < span && d < dim) x = vh[((start + j) % cap) * kv_heads * dim + d];
            bf16_pieces(x, &vpieces[warp][0][0][0] + row * 16 + col, AT_TILE);
        }
        __syncwarp();
        for (int p = 0; p < BF16_PIECES; ++p) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
            wmma::load_matrix_sync(a, reinterpret_cast<const __nv_bfloat16*>(&apieces[warp][p][0][0]), 16);
            for (int r = 0; r < BF16_PIECES; ++r) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(
                    b, reinterpret_cast<const __nv_bfloat16*>(&vpieces[warp][r][0][0]), 16);
                wmma::mma_sync(acc, a, b, acc);
            }
        }
        __syncwarp();
    }
    // Each warp's share of the sum, added in warp order, then each lane writes half of one
    // row of the tile, past the last query and past the head's own columns excepted.
    wmma::store_matrix_sync(&sums[warp][0][0], acc, 16, wmma::mem_row_major);
    __syncthreads();
    if (warp == 0) {
        unsigned int row = lane / 2, half = lane % 2;
        if (row < batch) {
            for (unsigned int i = 0; i < 8; ++i) {
                unsigned int in_tile = half * 8 + i;
                unsigned int e = (unsigned int)(dtile * 16) + in_tile;
                if (e < dim) {
                    float v = sums[0][row][in_tile];
                    for (int w = 1; w < AV_WARPS; ++w) v += sums[w][row][in_tile];
                    out[((unsigned long long)row * heads + h) * dim + e] = v;
                }
            }
        }
    }
}

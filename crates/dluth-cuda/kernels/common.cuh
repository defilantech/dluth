#pragma once

// The rules two or more kernel files share: how many tokens a position sees, and how a
// float goes in as BF16 pieces that add up to it. Included by attention.cu, bf16_tiles.cu
// and attention_tiles.cu, so each rule has one definition in the image.

// How many tokens, the newest included, the token at position `pos` may look at: all of
// them, or the last `window` when the layer has a window (window 0 means none).
__device__ __forceinline__ unsigned long long tokens_seen(unsigned long long pos, unsigned long long window) {
    return (window != 0 && pos + 1 > window) ? window : pos + 1;
}

// Pieces of a float, three: 24 significant bits in 8-bit pieces, the third exact.
#define BF16_PIECES 3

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

// Writes `f` as BF16_PIECES BF16 values that add up to it, `stride` apart. Each subtraction
// is exact: what a rounding leaves over is itself a float. An infinity is its first piece
// alone.
__device__ __forceinline__ void bf16_pieces(float f, unsigned short* out, unsigned int stride) {
    float left = f;
    for (int p = 0; p < BF16_PIECES; ++p) {
        unsigned short near = bf16_nearest(left);
        out[(size_t)p * stride] = near;
        float taken = __uint_as_float((unsigned int)near << 16);
        left = (taken - taken == 0.0f || left != left) ? left - taken : 0.0f;
    }
}

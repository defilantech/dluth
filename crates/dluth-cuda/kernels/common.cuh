#pragma once

// The rules two or more kernel files share: how many tokens a position sees, how a float
// becomes the two 16-bit floats that add up to it, and the widest sparse-attention head.
// Included by attention.cu, bf16_tiles.cu, attention_tiles.cu, qsa.cu and
// qsa_indexer.cu, so each rule has one definition in the image.

// How many tokens, the newest included, the token at position `pos` may look at: all of
// them, or the last `window` when the layer has a window (window 0 means none).
__device__ __forceinline__ unsigned long long tokens_seen(unsigned long long pos, unsigned long long window) {
    return (window != 0 && pos + 1 > window) ? window : pos + 1;
}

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

// A float as the two BF16 values that add up to it: the nearest, and the nearest to what
// that left over. Each subtraction is exact, so nothing is lost between them. A value that
// is not a number stays one in both, and an infinity is its first piece alone.
__device__ __forceinline__ void bf16_two(float f, unsigned short* hi, unsigned short* lo) {
    unsigned short near = bf16_nearest(f);
    float taken = __uint_as_float((unsigned int)near << 16);
    float left = (taken - taken == 0.0f || f != f) ? f - taken : 0.0f;
    *hi = near;
    *lo = bf16_nearest(left);
}

// The widest head the two Qwen sparse-attention kernels take, and the lanes of the warp
// that holds one. Both files share them because the build puts every kernel in one image.
#define QSA_DIM_MAX 256
#define QSA_LANES 32

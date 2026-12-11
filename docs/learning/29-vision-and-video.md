# 29. Vision and video on Qwen4

Qwen4-35B-A3B ships with a 27-block BF16 vision encoder (`model.visual.*`, 899 MB on the device) that
handles both still images and videos through the same transformer. This note covers how images and video
clips enter the model, how 3D interleaved mRoPE plugs into sparse attention without slowing down decode,
and what the measured numbers look like on a GB10.

## One vision encoder for images and video

Every input to the vision encoder is a grid of 3D spatiotemporal patches of shape `(3, 2, 16, 16)`:
3 color channels, `temporal_patch_size = 2`, and `patch_size = 16`, or 1,536 floats per patch. A still
image is treated as a 2-frame clip by duplicating its RGB pixels along the temporal axis; a video clip
is sampled according to `video_preprocessor_config.json` (bounded by `--max-video-frames`, default 64),
padded with a copy of its last frame when the frame count is odd, and grouped into `T = ceil(frames / 2)`
temporal pairs.

Smart resizing keeps each image or video frame within its configured pixel budget (`--max-image-pixels`,
default 4,194,304) and forces both dimensions to multiples of `patch_size * spatial_merge_size = 32`.
The patch projection (`Conv3D` with stride equal to kernel size) is a plain matrix product of
`[N_patches, 1536]` against `[1152, 1536]^T` plus bias. Bilinearly interpolated `48 x 48` position
embeddings (`align_corners = True`) are added to each frame, followed by 27 identical ViT blocks:

- `LayerNorm` with bias (`eps = 1e-6`),
- fused QKV projection, 2D axial RoPE over `(h, w)` across all 72 dimensions per head, bidirectional
  attention packed per frame via `cu_seqlens`, and output projection,
- `LayerNorm` and a 2-layer MLP (`1152 -> 4304 -> 1152`) with `gelu_pytorch_tanh`.

At the end of the encoder, a `2 x 2` spatial merger groups 4 adjacent patches into one visual token and
projects `4608 -> 4608 -> 2048` into the language model's hidden size. Images and video frames decode in
pure Rust (`crates/dluth-model/src/qwen4/image.rs` and `video.rs`); `.mp4`, `.webm`, `.mov`, and `.mkv`
containers decode through bounded `ffmpeg` and `ffprobe` subprocesses with `-nostdin`.

Every ViT linear layer has dimensions divisible by 16 (`1536`, `1152`, `3456`, `4304`, `4608`, `2048`),
so the CUDA vision path (`crates/dluth-cuda/src/vision.rs` and `kernels/vision.cu`) reuses the existing
`bf16_tiles` tensor-core GEMM for every projection. Replacing the scalar `head_dim = 72` attention kernel
with a BF16 tensor-core FlashAttention kernel (`vision_attend_seg_tc_d72`, split into five `16 x 16`
K-slices with the last slice zero-padded from 8 to 16) cut full 27-block ViT latency on a GB10 by 5.3x
to 6.9x:

| Input | Patches | Visual tokens | Scalar attention | Tensor-core attention |
|---|---:|---:|---:|---:|
| 1024x1024 image | 4,096 | 1,024 | 2,364 ms | 441 ms |
| 1920x1088 image | 8,160 | 2,040 | 9,061 ms | 1,255 ms |

Against the CPU oracle on a 128x128 input (64 patches across all 27 real BF16 blocks), the CUDA vision
encoder agrees within `max_abs = 2.761e-3` (`max_rel = 2.382e-3`).

## Embedding scatter, 3D mRoPE, and fast post-media decode

Qwen4 injects visual features only once, before layer 0: `<|image_pad|>` and `<|video_pad|>` rows in the
token embedding buffer are replaced by the merger's 2,048-wide output vectors, while per-layer n-gram
embeddings (PLE) continue hashing the raw token IDs unchanged. Gated DeltaNet layers carry no positional
encoding and run unchanged on mixed text and visual embeddings.

Full-attention (QSA) layers and their compressed-key indexers rotate queries and keys using 3D interleaved
mRoPE (`mrope_section = [11, 11, 10]` across `rotary_dim = 64`):

- Text tokens take `(p, p, p)`, which reduces bit-for-bit to 1D RoPE.
- Image tokens take `(t, h, w)` across the merged grid inside `<|vision_start|>...<|vision_end|>`.
- Video prompts emit one timestamped block per temporal pair (`<{t:.1} seconds><|vision_start|><|video_pad|>...<|vision_end|>`),
  and `compute_rope_index` assigns each temporal pair its own single-frame 2D grid.
- Each 4-token compressed QSA indexer block rotates by the 3D coordinate of slot 0 in that block, preserved
  in the staging state across prefill chunks.

After multimodal prefill finishes at sequence length `seq_len` with maximum 3D coordinate `max_pos`, the
model stores `rope_delta = (max_pos + 1) - seq_len`. Every later generated token is pure text at uniform
3D position `(pos + rope_delta, pos + rope_delta, pos + rope_delta)`. Passing a separate `d_rope_pos`
device slot into the QSA prep, indexer, and rollback kernels keeps captured CUDA graphs, grouped NVFP4
verification, and both MTP and DFlash2 speculative decoding active after image and video prompts.

During benchmarking on a GB10, two bugs surfaced and were fixed:

1. `Qsa::prepare_step` sized the dense-mode `scores_buf` scratch slot by `score_blocks_cap` (0 below
   `indexer_budget`), while `Qsa::step_with_dpos` sized it by `end / compress_ratio`. Crossing a multiple
   of `compress_ratio` between the warm step and the capture step triggered `cuMemAlloc` inside
   `cuStreamBeginCapture`. Making both agree on `blocks = 0` on the dense path eliminated the failure.
2. `feed_multimodal_batch` previously fell back to token-by-token prefill when MTP was active. Adding
   3D mRoPE support to `mtp_run_sweep` cut default MTP multimodal prompt time by 8x to 12x (for example,
   1024x1024 dropped from 26.9 s to 2.61 s).

## Content-addressed prefix caching and untrusted media

Two different images of the same dimensions expand to the exact same sequence of `<|image_pad|>` token
IDs. Keying the prefix cache only on token IDs would collide across images and reuse the wrong KV state.
`dluth-serve` computes a FIPS 180-4 SHA-256 digest over each decoded image payload (or ordered video
frame list plus optional `fps`) and stores `(start, end, sha256)` spans alongside cached token prefixes.
Follow-up turns on the same image or video hit the live device state directly and skip the vision encoder,
while a different image of the same resolution misses cleanly.

Because the server makes no outgoing connections, `dluth-serve` accepts inline `data:image/...;base64,...`,
`data:video/...;base64,...`, and frame-array parts, and refuses all `http://` and `https://` media URLs
with HTTP 400.

## Measured on a GB10

Measured on a GB10 serving `Qwen4-35B-A3B-BE-NVFP4` (`--context 16384 --effort off`, temperature 0) with
either the built-in MTP head (1 guess, 25.4 GB device weights, 18 s boot) or DFlash2 (7 guesses, 26.1 GB
device weights, 21 s boot). Turn 1 sends the image or video plus a short question; Turn 2 asks a follow-up
question reusing the live prefix.

| Workload | Prompt tokens | MTP T1 prompt | MTP T2 cached | MTP decode | DFlash2 T1 prompt | DFlash2 T2 cached | DFlash2 decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512x512 image | 290 | 0.96 s | 0.21 s | 44.6 tok/s | 0.96 s | 0.16 s | 37.7 tok/s |
| 1024x1024 image | 1,058 | 2.61 s | 0.14 s | 50.0 tok/s | 2.09 s | 0.12 s | 53.9 tok/s |
| 1920x1088 image | 2,074 | 4.60 s | 0.20 s | 38.2 tok/s | 4.32 s | 0.12 s | 33.5 tok/s |
| 8-frame 512x512 video | 1,092 | 2.35 s | 0.14 s | 49.4 tok/s | 2.03 s | 0.12 s | 30.5 tok/s |
| 16-frame 512x512 video | 2,148 | 3.55 s | 0.14 s | 46.5 tok/s | 3.24 s | 0.12 s | 37.2 tok/s |

MTP and DFlash2 produced identical greedy replies on every case, and every Turn 2 follow-up reused the
full multimodal prefix (`300` to `2,157` cached tokens) without re-running the vision encoder.

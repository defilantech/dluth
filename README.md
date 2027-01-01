# Dlúth

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/dluth-logo-dark.svg" />
    <img src="docs/images/dluth-logo-light.svg" alt="Dlúth" width="400" height="140" />
  </picture>
</p>

*Dlúth* (Irish, pronounced roughly "dlooh"): dense, compact, close-knit; also the warp threads in weaving.
Written `dluth` in code.

A lean, from-scratch LLM inference engine in Rust. Planned targets: Apple Silicon, AMD Strix Halo, and NVIDIA
GB10 and B200. The engine contains no Python and does no just-in-time compilation; kernels are compiled ahead
of time.

Status: early, and usable for one model on one machine. Inkling 2 Mini, Qwen4-35B-A3B, DeepSeek-V4.1-Flash,
Muse-Glimmer-1.5-30B, and Ling-3.3-flash run on NVIDIA GB10, and NemoChonk-Nano-95B-A7B-Preview runs on an AMD
Strix Halo (`gfx1151`), with every value of the forward pass on the GPU, and can be served in the
chat-completions format. All supported models run on the CPU, slowly, as the reference each faster path is
checked against.

- **Qwen3-8B** (dense), CPU only. Its output matches the reference implementation token for token.
- **Inkling 2 Mini** (text input only, no images): a looped mixture-of-experts model with 4-bit and 8-bit
  weights, run straight from the released checkpoint, on the CPU and on the GB10. Against the reference run
  in 32-bit floats, both pick the same token at every recorded step, and every recorded log-probability is
  within four times the reference's own difference from itself (about 0.00015; measured: 0.00005). A tiny
  model of the same architecture, small enough to exercise every rule, is checked the same way in CI.
- **Qwen4-35B-A3B** (text, images, and video): a hybrid Gated DeltaNet and sparse-attention
  mixture-of-experts model with hyper-connections, per-layer n-gram embeddings (PLE), and a 27-block
  BF16 vision encoder, run in BF16 or in NVIDIA ModelOpt mixed precision (NVFP4 routed experts with FP8
  PLE and BF16 core and vision weights) on the CPU and on the GB10 with a paged BF16 key and value store,
  FP8-E4M3 indexer keys, 3D interleaved mRoPE, chunked WY Gated DeltaNet prefill, batched prompt sweeps,
  media-hashed prefix caching, device-side top-k routing, and a bounded-RSS or resident PLE reader.
- **DeepSeek-V4.1-Flash** (`deepseek_v41`, text backbone, Engram, DSpark MTP, and 32-layer ViT vision
  encoder with 3x3 Aligner): a 40-layer mixture-of-experts model with lagged 4-stream manifold
  hyper-connections (Sinkhorn-Knopp), compressed sparse latent attention with two-level indexer selection
  and inverse RoPE, 384 MXFP4 routed experts, 2D block-32 FP8 linear weights, disk-backed MXFP8 Engram
  n-gram tables, and a 3-layer DSpark speculative draft head. Runs on the CPU reference oracle
  (`dluth generate` and `dluth serve`, verified against the PyTorch reference fixture in single-rank and
  3-rank `EP=3` modes) and on NVIDIA GB10 clusters via `dluth-cuda serve` with Split-K BF16 Tensor Core
  sparse FlashMQA, lossless BF16 compressed KV and indexer keys, batched `sm_121a` `m16n8k16` BF16 Tensor
  Core indexer scoring with compact candidate pruning and 512-thread per-warp-histogram radix top-k,
  zero-barrier direct Split-K and 64x64 hardware block-scaled `sm_121a` `m16n8k32` FP8 and BF16 Tensor
  Core GEMMs and fused gate+up+SwiGLU, zero-skew TP-sharded hardware `mxf8f6f4` MXFP4xFP8 Tensor Core
  routed MoE with parallel token grouping, overlapped background Engram prefetch, 8-thread slab weight
  loading, GPU-side greedy verification, and pure-Rust sharding (`--world-size`) over direct-mesh
  `libibverbs` RoCE v2 inline control and 8 MiB single-round collective RDMA or TCP (no NCCL).

- **Muse-Glimmer-1.5-30B** (`muse_glimmer`, BF16 or ModelOpt `MIXED_PRECISION` NVFP4 + MXFP8): a
  52-layer dense transformer with a 3:1 `[sliding_attention, sliding_attention, sliding_attention, full_attention]`
  pattern (2,048-token RoPE sliding window on local layers, NoPE on global layers), centered pre/post norms,
  weightless Q/K RMSNorm with `qk_scale_factor`, sigmoid attention gating, logit softcapping, a 50-layer
  ViT-G/14 perception encoder (MXFP8 attention and `fc2`, W4A16 NVFP4 `fc1`, BF16 `patch_embedding`,
  `vision_adapter`, and `vision_projection`, weightless `perception_emb_norm`), Harmony reasoning
  (`to=self` / `to=user` / `to=commentary`), and ATEM `<atem:function_calls>` tool calling. Runs on
  the CPU reference oracle (`dluth generate` with repeatable `--image`/`--video` and `dluth serve`, verified
  against a pure-Python tiny fixture and a recorded 30B greedy golden) and on an NVIDIA GB10 via `dluth-cuda serve`
  with native `sm_121a` `m16n8k64` NVFP4 block-scaled MMA prefill and verify, FlashDecoding split-K attention,
  Tensor Core MXFP8 + W4A16 NVFP4 ViT-G/14 encoding (`head_dim = 96` BF16 TC FlashAttention, `346.2 ms` at
  512x512 and `1,522.9 ms` at 1024x1024), optional W4A16 NVFP4 DFlash-2 block-diffusion speculative decoding
  (`--draft`, `block_size = 16`, non-causal draft block), and optional unit-global-scale NVFP4 global KV
  compression (`--kv-cache fp4`, 3.56x smaller global KV). With `--draft`, `--kv-cache fp4`, and the 1.74 GB
  vision encoder at `--context 262144`, it holds `20.4 GB` on the GB10 after `21 s`, reads 8K prompts at
  `241.2` tokens/s, and decodes at `33.4` median generated tokens/s (`34.9` peak, `5.45` tokens/sweep,
  matching `--guesses 0` token for token) and `18.4` tokens/s at 8K context.
- **NemoChonk-Nano-95B-A7B-Preview** (`params.json` / Tekken v15, text + Pixtral vision): a 40-layer hybrid
  mixture-of-experts model combining 3-stream Wide Residuals, 32 Gated DeltaProduct (Householder-3 linear
  attention) layers, 8 NoPE DeepSeek Sparse Attention (DSA, `topk = 2048`) MQA layers, shortcut MoE with
  512 MXFP4 routed experts (`top_k = 10`, normalized-sigmoid score-space bias routing) plus BF16 shared
  experts and clamped squared-ReLU activations, a 30-layer Pixtral vision encoder with 2D complex RoPE,
  spatial `PatchMerger`, and `VisionLanguageAdapter` (`--image` and OpenAI `image_url`), `[THINK]`/`[/THINK]`
  reasoning, and `[TOOL_CALLS]`/`[ARGS]` tool calling. Runs on the CPU reference oracle (`dluth generate` and
  `dluth serve`, verified against a seeded tiny fixture and the real 95.2B checkpoint) and on an AMD Strix
  Halo (`gfx1151`) via `dluth-hip serve` and `dluth-hip generate` with ahead-of-time Wave32 HIP kernels,
  L2-swizzled RDNA 3.5 BF16 WMMA and grouped MXFP4 MoE WMMA prefill, all-in-LDS chunked WY GDP and packed
  FP8-E4M3 shared-KV DSA prefill with WMMA indexer scoring, HIP Graph decode and verification replay (`B <= 8`),
  16 MiB staged weight upload, and built-in adaptive Shortcut-MoE MTP speculative decoding (Q4_0 draft `lm_head`)
  paired with prompt/output n-gram suffix lookup (target model stays exact BF16 + MXFP4). At `--context 1048576`
  (1M tokens in `74 GiB` unified memory), it encodes `20x20` patch (`100` merged token) images in `183.5 ms`,
  prefills cold prompts at `2,020.1` tokens/s in the 4K kernel profile (`2,006.4` server prompt tokens/s and
  `1,890.0` HTTP TTFT tokens/s at 4K, `1,778.2` HTTP TTFT tokens/s at 8K, `1,761.9` at 32K, `1,712.0` at 64K,
  and `1,676.1` at 85.1K with exact needle recall, using unified 4-barrier FP8/FP32 RDNA 3.5 BF16 WMMA FlashMQA,
  zero-byte per-row circular K-tile rotation, templated BF16-fused parallel Phase-1/Phase-2 chunked WY GDP,
  zero-deinterleave strided MoE routing and input conversion, and 512-thread `BM=128, BN=256` target linear
  and MXFP4 MoE prefill), restores cached 8K to 32K multi-turn and cross-session prefixes (including stripped
  `[THINK]` turns) from packed-FP8 host snapshots (`--cache-mb 2048`) in `0.11` to `0.15 s` prompt time (`0.24`
  to `0.26 s` TTFT), and decodes the real 95.2B checkpoint (with zero-deinterleave GDP/MoE, single-pass
  hardware `v_dot2_f32_bf16` verification for `B <= 16`, bit-exact GPU near-best candidate filtering for sampled
  verification, and adaptive MTP + up to 15-token lossless n-gram suffix verification) at `34.3` to `38.6`
  tokens/s on Rust coding (`69.0` to `70.3 ms/sweep`), `83.2` tokens/s greedy (`80.8` tokens/s sampled) on code
  edits/refactors, `30.1` tokens/s sampled (`temperature=0.7`) on Rust coding, and `34.7` to `42.4` tokens/s at
  8K to 85K context, matching `--guesses 0` and the CPU oracle. With opt-in `--linear-quant q8` (block-32 `Q8_0`
  on-load quantization of eligible BF16 projections and Q8-calibrated adaptive MTP confidence gating, `71 GiB`
  unified memory at 1M context), decode rises to `46.3` tokens/s on Rust coding (`47.2 ms/sweep`), `42.9`
  tokens/s sampled (`temperature=0.7`, `45.5 ms/sweep`), `43.3` tokens/s on math proofs, `37.2` tokens/s on
  technical prose, `95.1` tokens/s greedy (`80.3` tokens/s sampled) on code edits, and `41.4` to `49.6`
  tokens/s at 8K to 85K context with `1,958.0` server prompt tokens/s (`1,861.5` HTTP TTFT) at 4K, `1,736.8`
  at 8K, `1,708.5` at 32K, `1,660.3` at 64K, and `1,625.6` at 85.1K (exact needle recall).

- **Ling-3.3-flash** (`bailing_moe_v3_vl` / `bailing_hybrid`, multimodal vision + video + text backbone +
  official DSpark speculative drafter): a 560B-parameter (25B active), 72-layer hybrid mixture-of-experts
  model combining 63 KDA (Gated DeltaNet) linear-attention layers and 9 CSA (Compressed Sparse Attention)
  absorbed MLA layers with head-wise sigmoid gating, 512 routed experts (`top_k = 8`, group-limited sigmoid
  routing with expert bias) plus shared experts, 2D block-128 FP8 linear weights, `<think>`/`</think>`
  reasoning, XML `<tool_call>` tool calling, and a 27-layer `qwen3_moe_vit` vision encoder (`linear_proj`
  projector, 3D interleaved video/image mRoPE across CSA MLA and indexer, inline images and video frames or
  `ffmpeg`-decoded video containers). Runs on the CPU reference oracle (`dluth generate` with `--image` /
  `--video` and `dluth serve`, verified against seeded tiny BF16/FP8/NVFP4/MXFP4 fixtures and CPU DSpark +
  vision oracles) and across NVIDIA GB10 clusters via `dluth-cuda serve` (`--world-size`, `EP=3`/`TP=3` over
  direct-mesh `libibverbs` RoCE v2 or TCP) using offline group-balanced interleaved NVFP4 expert pre-sharding
  (`dluth-cuda shard-ling3`, shard v2 `e % world_size == rank` with v1 backward compatibility), full-cacheline
  `K=256` Blackwell `m16n8k64` NVFP4 Tensor Core MoE, 2-row-per-warp FP8 and BF16 tiled GEMMs, 2-stage
  `cp.async` XOR-swizzled `128x64 K=128` `sm_121a` FP8 Tensor Core prefill with direct-BF16 epilogue, `64x64`
  `m16n8k16` BF16 Tensor Core prefill (MoE routers, CSA indexer, DSpark KV injection), fused KDA conv1d+prep
  and 3-stage split-KDA prefill, fused residual+RMSNorm+FP8 quantization, split-K and 8-head shared-KV tiled
  MLA (`l3_csa_mla_attn_gate_d512_splitk_s1`), multi-query batched CSA indexer scoring
  (`l3_csa_indexer_score_blocks_tc_batch`) with 4-pass 256-bucket IEEE-754 radix top-k block selection,
  vocab-sharded `embed_tokens`, disjoint `work_arena` scratch aliasing, compact BF16 or FP8
  (`--kv-cache bf16|fp8`) CSA KV cache, zero-copy `IBV_WR_RDMA_WRITE_WITH_IMM` AllGather with 16 KiB dual-rail
  threshold, per-segment CUDA Graph replay (with folded `ar_f32` copy and captured pre-verify checkpoints),
  rank-0-only GPU vision encoding (`vision.safetensors` or `DLUTH_LING3_VISION`, BF16 broadcast to workers,
  SHA-256 visual-embedding and prefix cache isolation), an O(1) 512K-wide hash-indexed suffix matcher with
  hybrid DSpark-tail extension, and an optional GPU-resident 3-layer bidirectional SWA-2048 MLA + NVFP4
  routed-expert DSpark speculative drafter (`--draft`, zero-snapshot O(1) KDA replay rollback across
  `batch = 2..=16`, lossless exact greedy match against `--guesses 0`). On a 3-node NVIDIA GB10 cluster (200GbE
  dual-rail RoCE v2, `--context 524288`, `--kv-cache fp8`, `--prompt-batch 4096`, `--guesses 5`,
  `--cache-mb 256`, `~104.6 GiB` estimated device footprint per node plus `862 MiB` rank-0 vision shard), it
  boots from v2 interleaved NVFP4 + DSpark + vision in `85.2 s`, prefills cold prompts at `1,210.4` server
  prompt tokens/s at 87.5K (`72.26 s`), `1,152.3` tokens/s at 179.4K (`155.73 s`), and `1,103.5` tokens/s at
  260.7K (`236.27 s`) with exact needle recall at every depth (an `8.0x` prefill speedup over the initial `151`
  tokens/s baseline), decodes Rust code at `43.3` server tokens/s (`97.0 ms/sweep`), short-context code edits
  at `71.4` tokens/s (`83.2%` acceptance), `<tool_call>` JSON at `47.7` tokens/s (`94.2 ms/sweep`), long-context
  prose at `30.2` to `33.4` tokens/s (`99.8` to `105.1 ms/sweep`, staying flat at `101.9 ms/sweep` / `33.4`
  tokens/s at 260.7K context), and 145.2K long-context code edits (matching code ~144K tokens back via the
  512K suffix index) at `65.8` tokens/s (`79.4%` acceptance), with cold image prefill in `0.43 s` (`0.17 s`
  cached multi-turn reuse).

On the GB10, Inkling 2 Mini generates about 28 tokens per second one token at a time and reads a prompt at
about 135 to 270 tokens per second, depending on how much text is already there. With the draft head that
ships in the checkpoint proposing tokens, which the
model checks several per sweep of the weights, it generates 30 to 39 tokens per second depending on the
text, and the text is the same as without. Qwen4-35B-A3B in BF16 (sequential prefill baseline before chunked
DeltaNet) serves at 14.8 generated and 18.9 prompt tokens per second at empty context, 7.1 generated and 8.5
prompt tokens per second at 8K context, and 4.6 generated and 6.3 prompt tokens per second at 32K context.
With ModelOpt NVFP4 routed experts, resident FP8 PLE, `sm_121a` native NVFP4 block-scaled MMA prefill,
FlashDecoding split-K sparse attention, fused decode kernels with CUDA Graph replay, chunked WY Gated DeltaNet
prefill, and parallel FP8-E4M3 indexer scans (default context 262,144 tokens, 524,288 verified), it boots in
18 s (21 s with `--draft`, including the 899 MB BF16 vision encoder) and serves text at 38.5 generated tokens
per second without drafting (35.7 at 8K context), 50.5 generated tokens per second with its built-in MTP draft
head (49.4 at 8K, 25.4 GB device weights), and 63.0 to 68.7 median generated tokens per second with an optional
DFlash2 drafter via `--draft` (64.6 at 8K with 7.71 s first token and 1,022.8 prompt tokens per second,
26.1 GB device weights), matching `--guesses 0` token for token. On the same GB10, the 27-block CUDA vision
encoder runs a 1024x1024 image (4,096 patches, 1,024 tokens) in 441 ms and a 1920x1088 image (8,160 patches,
2,040 tokens) in 1,255 ms; end-to-end multimodal prompts finish in 0.96 s for a 512x512 image, 2.09 s (DFlash2)
or 2.61 s (MTP) for a 1024x1024 image, 4.32 s (DFlash2) or 4.60 s (MTP) for a 1920x1088 image, 2.03 s to 2.35 s
for an 8-frame 512x512 video, and 3.24 s to 3.55 s for a 16-frame 512x512 video, with cached follow-up turns
reusing the visual prefix in 0.12 s to 0.21 s and decoding at 38 to 54 tokens per second. With continuous batching
enabled (`--max-batch`), concurrent Qwen4-35B-A3B NVFP4 decode on the same GB10 scales from 37.0 aggregate tokens
per second at batch 1 to 72.1 at batch 2 (36.1 per slot), 124.8 at batch 4 (31.2 per slot), and 166.7 at batch 8
(20.8 per slot) while matching solo greedy output token for token and resuming DFlash2 or MTP speculation whenever
only one request is active. On a 3-node NVIDIA GB10 cluster (`ahazidgx1/2/3`, 200GbE direct-mesh RoCE v2,
`TP=3` across attention, routed MoE, shared expert, and `lm_head`, Engram on disk), DeepSeek-V4.1-Flash
(476 GB FP8+MXFP4 checkpoint) loads in 81.7 s at `--context 8192` (96.37 GiB estimated device footprint per
node) and in 83.5 s at `--context 524288` (96.77 GiB estimated device footprint per node using lossless packed
NVFP4-E4M3 compressed KV and MXFP4-UE8M0 indexer keys, leaving 13+ GiB free plus reclaimable host headroom per
node). With 5 DSpark guesses per sweep (using 1-round Gumbel-Max probabilistic DSpark drafting and distributed
GPU rejection sampling for unfiltered `temperature > 0` requests, 1-hop dual-rail 3-node triangle RDMA
ReduceScatter/AllGather collectives, native Blackwell `m16n8k64` MXFP4 indexer Tensor Core scoring, 64x64
double-buffered MXFP4 routed MoE prefill tiles, coalesced `mxf8f6f4` `B<=8` FP8 and MXFP4 decode kernels,
cross-chunk BF16 Engram prefetch, and per-layer CUDA Graph capture) and default `--prompt-batch 4096`, it
prefills a 222,271-token cold codebase prompt at `--context 524288` in 185.81 s (1,196.2 prompt tokens per
second) with exact needle recall, answers warm 222,294-token follow-ups in 0.17 s live or 0.50 s after a
222,331-token host prefix snapshot restore (928 to 935 MiB host `RssAnon` per rank), and decodes at 66.2 to
68.9 ms per sweep (51.6 to 69.0 generated tokens per second greedy, 52.7 to 59.1 at `temperature=1.0` with
`reasoning_effort: "off"`, and 46.5 on `reasoning_effort: "high"` at `temperature=1.0`) with zero RoCE v2 RNR
or sequence errors. With Blackwell BF16 Tensor Core ViT linear and `head_dim=64` FlashAttention-2 kernels on
rank 0 and a bounded host-memory BF16 image-embedding LRU cache keyed by SHA-256, the same 3-node GB10 cluster
prefills a cold full-resolution screenshot (1,012 prompt tokens) in 4.35 s (down from 22.65 s with scalar ViT
kernels), re-prefills the same screenshot across a system-prompt switch (0 KV reuse) in 1.43 s with zero ViT
re-encoding, and answers warm KV-cached follow-ups in 0.05 s. On the same 3-node GB10 cluster (200GbE
dual-rail direct-mesh RoCE v2 with Direct-MR zero-copy `RDMA_WRITE_WITH_IMM` collectives), Ling-3.3-flash
(560B total / 25B active, 63 KDA + 9 CSA layers, NVFP4 routed experts, FP8 CSA KV cache at
`--context 524288`, DSpark NVFP4 drafter, and rank-0 vision encoder) boots from pre-sharded `.dluth` shards
in 113 s (`104.57 GiB` estimated device footprint per node), prefills cold prompts at 1,211.8 to 1,254.0
prompt tokens per second from 7.1K to 28.1K tokens, 1,206.5 tokens per second at 88.3K tokens, and 1,151.9
tokens per second at 176.5K tokens with exact needle recall, and decodes at 68.1 generated tokens per second
on verbatim code edits, 35.9 on tool calls, 34.0 at 88.3K context (25.6 at 176.5K), and 0.17 s on cached
multimodal follow-up turns.
Deliberately planted bugs must make named tests fail, on the CPU and on the GPU.

    cargo run --release -- generate --model <model directory> --prompt "What is the capital of Ireland?"

The program reads the model type from the directory's `config.json` (or `params.json` for NemoChonk).
`--effort` sets the reasoning effort: `none`, `minimal`, `low`, `medium`, `high`, `xhigh` for Inkling,
`off`, `low`, `high`, `xhigh` for Qwen4, `off`, `low`, `high`, `max`, or an integer `1..=100` for
DeepSeek-V4.1, `low`, `medium`, `high`, `xhigh` for Muse-Glimmer-1.5, and `low`, `high`, `max` for
NemoChonk (the default is `high`).

## Serve

    cargo run --release -p dluth-cuda --bin dluth-cuda -- serve --model <model directory>
    cargo run --release -p dluth-hip --bin dluth-hip -- serve --model <model directory>

serves an Inkling 2, Qwen4, DeepSeek-V4.1, Muse-Glimmer-1.5, or Ling-3.3 model on NVIDIA GB10, or a NemoChonk
model on an AMD Strix Halo (`gfx1151`), at `http://127.0.0.1:8080/v1` (`dluth serve` does the same on the CPU,
which is only good for trying the interface). It answers `POST /v1/chat/completions`, streamed or whole,
`GET /v1/models`, `GET /health`, `GET /metrics` and `GET /idle`.

| Argument | Meaning | Default |
|---|---|---|
| `--listen <address:port>` | where to listen; `0.0.0.0:8080` for other machines | `127.0.0.1:8080` |
| `--context <tokens>` | longest conversation, prompt and reply together | 8192 (Inkling), 262144 (Qwen4), 163840 (DeepSeek-V4.1), 65536 (Muse-Glimmer-1.5, NemoChonk, Ling-3.3) |
| `--name <name>` | the name the model is listed under | the directory's name |
| `--guesses <n>` | guessed tokens checked per sweep; 0 for none | 2 with Inkling draft head, 1 with Qwen4 MTP head, 5 adaptive with NemoChonk MTP head (+15 n-gram suffix), 5 adaptive with DeepSeek-V4.1 DSpark head (+15 n-gram suffix), 5 with Ling-3.3 `--draft`, 7 with Qwen4 `--draft`, 7..=15 adaptive with Muse-Glimmer `--draft`, else 4 |
| `--head on\|off` | use the checkpoint's draft or MTP head as the guesser, where it has one | on |
| `--draft <directory>` | optional external DFlash2 (Qwen4, Muse-Glimmer-1.5) or DSpark (Ling-3.3) draft model directory | none |
| `--kv-cache bf16\|fp8\|fp4` | KV cache precision override (`fp4` enables unit-global-scale NVFP4 on Muse-Glimmer-1.5 global layers; `fp8` enables E4M3 latent + BF16 RoPE CSA KV on Ling-3.3 for 512K context on 3x GB10) | bf16 |
| `--linear-quant bf16\|q8` | target linear weight precision for NemoChonk on Strix Halo HIP (`q8` quantizes eligible BF16 projections on-load to block-32 `Q8_0`, saving ~3.7 GB unified memory) | bf16 |
| `--match <n>` | without the head: last tokens that must have appeared before for a guess | 2 |
| `--prompt-batch <n>` | tokens of a prompt read per sweep, at most 1,024 on Inkling/Qwen4 or 4,096 on DeepSeek-V4.1, Ling-3.3, and NemoChonk HIP on the GPU | 16; 256 (Inkling), 512 (Qwen4, Muse-Glimmer-1.5), or 4096 (DeepSeek-V4.1, Ling-3.3, NemoChonk HIP) on the GPU |
| `--temperature <t>` | used when a request does not set one; 0 is greedy | 1 (or checkpoint `generation_config.json` for Qwen4) |
| `--top-p <p>` | nucleus sampling threshold in `(0, 1]` when a request does not set `top_p` | 1 (or checkpoint `generation_config.json` for Qwen4) |
| `--top-k <k>` | keep at most `k` highest-scoring tokens before `top_p`; 0 disables | 0 (or checkpoint `generation_config.json` for Qwen4) |
| `--presence-penalty <p>` | subtract `p` in `[-2, 2]` from logits of tokens already emitted in the reply (resets at `</think>` on Qwen4); 0 disables | 0 |
| `--thinking-budget <n>` | cap Qwen4 or Ling-3.3 `<think>` tokens and force `</think>` to continue with the answer; 0 uses the model default (for Ling-3.3, `reasoning_effort` maps `minimal`/`low`/`medium`/`high` to `512`/`1536`/`4096`/`8192` and `xhigh`/`max` to unbounded; `chat_template_kwargs.enable_thinking` is also accepted) | 0 |
| `--effort <level>` | reasoning effort when a request does not set `reasoning_effort` (`off`, `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) | high |
| `--queue <n>` | requests that may wait for the model | 8 |
| `--max-batch <n>` | concurrent active sequences for Qwen4 (values above 1 enable continuous batching; refused for other models) | 1 |
| `--cache-mb <MiB>` | host memory budget for recent Qwen4, DeepSeek-V4.1, NemoChonk, and Ling-3.3 conversation prefixes (per rank in multi-node); 0 disables host prefix snapshots | 2048 (512 on full-scale Ling-3.3) |
| `--max-image-pixels <pixels>` | maximum decoded pixel area (`width * height`) per input image for vision-capable Qwen4, DeepSeek-V4.1, Muse-Glimmer-1.5, NemoChonk, and Ling-3.3 models | 4194304 |
| `--max-video-frames <frames>` | maximum sampled frames per input video for vision-capable Qwen4, Muse-Glimmer-1.5, and Ling-3.3 models | 64 |
| `--rank <rank>` | expert-parallel rank in `0..world_size` for multi-node `dluth-cuda` DeepSeek-V4.1 and Ling-3.3 serving (falls back to `DLUTH_RANK` or `RANK`) | 0 |
| `--world-size <ranks>` | total expert-parallel ranks for multi-node `dluth-cuda` DeepSeek-V4.1 and Ling-3.3 serving (falls back to `DLUTH_WORLD_SIZE` or `WORLD_SIZE`) | 1 |
| `--master-addr <host:port>` | rank 0 TCP rendezvous address when `--world-size > 1` (falls back to `DLUTH_MASTER_ADDR`, or `MASTER_ADDR` with `MASTER_PORT`, default 29500) | none |
| `--comm auto\|rdma\|tcp` | collective transport for `--world-size > 1` (`libibverbs` RoCE v2 or TCP; `DLUTH_RDMA_*` falls back to `NCCL_IB_HCA`, `NCCL_IB_GID_INDEX`, `NCCL_IB_TC`) | auto |

If the environment variable `DLUTH_API_KEY` is set, requests under `/v1/` must send it as a bearer token.

What to know before relying on it:

- One model per process. With the default `--max-batch 1`, requests are answered in turn; when the queue is full a
  request gets a 503 at once, and a client that stops reading its streamed reply without closing holds the model
  for up to 30 seconds before it is given up on. On Qwen4, setting `--max-batch <n>` above 1 enables continuous
  batching: up to `n` concurrent conversations share one weight read and one batched `lm_head` read per decode
  sweep, each with its own sampling parameters, stop strings, reasoning budget, and Gated DeltaNet, PLE, and paged
  KV state. Non-blocking per-connection writes keep a slow or disconnected client from stalling other active slots.
  When only one session is active, slot 0 keeps DFlash2 or MTP speculative drafting; arriving long prompts interleave
  in bounded 256-token chunks with 4 decode sweeps between chunks, and returning conversations prefer their warm
  idle device slot before falling back to the host LRU prefix cache.
- `GET /idle` answers 200 when no reply is being written and nothing waits, and 503 when the model is busy,
  so a router or an operator can drain before a roll. On SIGTERM or SIGINT the server stops accepting new
  requests, finishes the ones it has, and exits.
- From a request it reads `messages` (text; `system`, `developer`, `user`, `assistant` including `tool_calls`,
  and `tool`), `tools` (function definitions), `tool_choice` (`auto` or `none`), `max_completion_tokens` or
  `max_tokens`, `temperature`, `top_p`, `top_k`, `presence_penalty`, `thinking_budget`, `seed`, `stop`,
  `stream`, `stream_options.include_usage` and `reasoning_effort`. For Qwen4, declared tools render in the
  model's published template, valid tool calls return in `tool_calls` with `finish_reason: "tool_calls"` in
  both whole and streamed replies, and malformed tool output returns as plain text. Inkling refuses tool
  requests and non-zero `thinking_budget` with a 400. Non-function tools, forced `tool_choice`, images and `n`
  above 1 are refused with a 400, not ignored.
- The model's thinking comes back as `reasoning_content`, apart from `content`, and
  `usage.completion_tokens_details.reasoning_tokens` reports how many completion tokens were thinking. For
  Qwen4, `<think>` and `</think>` split the stream when reasoning is enabled, `reasoning_effort: "off"` emits
  only `content`, and a positive `thinking_budget` (or `--thinking-budget`) forces `</think>` once the cap is
  reached so the model continues with its answer.
- Vision-capable Qwen4 and Muse-Glimmer-1.5 checkpoints accept inline OpenAI `image_url` (`data:image/<type>;base64,...`),
  `input_image`, `video_url` (`data:video/<type>;base64,...`), and `video` (inline container URI or array of
  `data:image/<type>;base64,...` frame URIs with optional `fps`) parts in `user` and `tool` messages. Local
  `dluth generate` also accepts repeatable `--image <path>` and `--video <path>` (a frame directory in pure
  Rust, or an `.mp4`/`.webm`/`.mov`/`.mkv` container when `ffmpeg` and `ffprobe` are on `PATH`). Remote
  `http://` and `https://` media URLs are refused because the server makes no outgoing connections. Prefix
  cache entries key each image and video span by its SHA-256 digest so different media of the same dimensions
  never collide, and follow-up turns reuse earlier media states without re-running the vision encoder.
- For Inkling, the server keeps the conversation it answered last. For Qwen4, the active conversation stays
  live on the device so consecutive turns reuse its state in place with zero host copies, including after a
  length cutoff (`finish_reason: "length"`); switching to another conversation flushes it as a self-contained
  turn-boundary snapshot (Gated DeltaNet, conv1d, PLE, sparse-attention KV pages and indexer slabs, and MTP or
  DFlash2 state) into a host-memory LRU cache bounded by `--cache-mb` (default 2048 MiB), dropping the oldest
  conversation first when the budget is reached. A request that continues the live or any cached conversation
  (the same messages, declared tools, effort, and reply apart from outer whitespace, then more) reuses that
  prefix and only reads the new tokens; `usage.prompt_tokens_details.cached_tokens` reports how many tokens
  were reused. DeepSeek-V4.1 uses the same `--cache-mb` budget for turn-boundary prefix snapshots across both
  single-rank and multi-node expert-parallel serving, storing compressed KV and indexer keys in compact packed
  FP4 (NVFP4-E4M3 / MXFP4-UE8M0, or lossless BF16 on smaller configs), evicting older entries (and trimming
  freed glibc heap pages on Linux) before capturing a new snapshot, and keeping each rank's snapshots in local
  host memory in lockstep without transferring KV caches over the network. During multi-chunk prompt reads,
  DeepSeek-V4.1 overlaps the next chunk's sorted NVMe Engram lookups and BF16 packing with the current chunk's
  GPU forward pass. When the checkpoint includes `vision_config`, DeepSeek-V4.1 also accepts inline `image_url`
  content parts, loading the ViT and Aligner encoder on rank 0 only in multi-node serving (using Blackwell BF16
  Tensor Core GEMM and `head_dim=64` FlashAttention-2 kernels on GB10), broadcasting image embeddings to worker
  ranks, keying prefix snapshots on each image's SHA-256 digest so follow-up turns skip re-encoding and same-size
  images never collide, and caching encoded image embeddings in a bounded host-memory BF16 LRU (up to
  `min(cache_bytes / 4, 256 MiB)`, disabled when `--cache-mb 0`) so prefix misses such as system-prompt or mode
  switches reuse historical image embeddings without re-running the ViT encoder. While waiting in the
  queue or during long prompt reads, the server checks for client disconnect, drops or cancels closed peers
  early, and emits periodic SSE comment keepalives (`: keepalive`) on streamed requests. When a client
  disconnects during or right after prefill, Qwen4 retains the prefilled prefix snapshot in the LRU cache (when
  within budget) and DeepSeek-V4.1 retains the live partial prefix on the device so an immediate retry resumes
  instead of starting from zero.
- Message text is put into the model's chat format as it is. Text that contains the model's special token
  strings is read as those tokens, as with the model's own template. Do not expose the server to people
  you would not let write the whole prompt.
- It speaks plain HTTP. Put it behind something that does TLS if it leaves a trusted network.

To run it in Kubernetes under LLMKube, see [docs/llmkube.md](docs/llmkube.md).

To time a server from the outside, this one or any other that speaks the same format, see
[docs/measuring.md](docs/measuring.md).

## Build

    cargo build --release
    cargo test

Neither command needs a GPU or a GPU toolchain.

The CUDA backend is a separate crate, `dluth-cuda`, that those commands skip. It needs an NVIDIA GPU, the CUDA
toolkit (found through `CUDA_HOME`, default `/usr/local/cuda`) and libclang:

    cargo test -p dluth-cuda

Its kernels are compiled for one GPU architecture, currently `sm_121a` (the GB10). Loading the built-in
kernels checks the device first and refuses any other architecture.

The AMD HIP backend is a separate crate, `dluth-hip`, also skipped by default builds. It needs an AMD
Strix Halo (`gfx1151`) GPU, the ROCm toolkit (found through `ROCM_PATH`, default `/opt/rocm`), and libclang:

    cargo test --release -p dluth-hip

Its kernels are compiled ahead of time for `gfx1151` and checked at load time against the device's architecture.

Design notes written for readers new to inference engines are in `docs/learning/`.

## Contribute

Changes reach `main` through pull requests. Each one needs:

- a `Signed-off-by` line on every commit (`git commit -s`), which states that you may contribute the
  change under the project's license (the [Developer Certificate of Origin](https://developercertificate.org));
- the `cpu` and `mutants` checks passing. `cpu` is the formatting, clippy and test commands under
  "Build"; `mutants` plants known bugs and fails if the tests miss one;
- an approval from a code owner.

The engineering conventions that agents and contributors share are in [`AGENTS.md`](AGENTS.md).

Approved pull requests go through a merge queue and land as one squashed commit.

License: Apache-2.0. Site: https://dluth.dev

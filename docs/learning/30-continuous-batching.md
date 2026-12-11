# 30. Continuous batching on Qwen4

Single-sequence decode on a GB10 is memory-bandwidth-bound: generating one token of Qwen4-35B-A3B NVFP4
reads the dense projections, shared experts, active routed experts, and the 1.02 GB unembedding matrix for
one vector. Serving two or more concurrent agents by running separate replicas multiplies weight memory
cost, while serial queueing leaves callers waiting until the active reply finishes. Continuous batching
(`--max-batch <n>`) shares one model instance and one weight read across up to `n` active sequences at
per-token granularity.

## Independent slots and shared weights

`Qwen4<'w, O>` splits shared read-only weights (`cfg`, `embed`, `unembed`, `layers`, `final_mixer`, optional
MTP and DFlash2 drafters) from per-sequence mutable state in `Qwen4Slot<O>` (layer passes, PLE convolution
history, `pos_thw`, `rope_delta`, last hidden state, and sequence position). On the GPU, `CudaQwen4Ops`
keeps one shared `PleIo` table per PLE layer instead of one per pass, so `n` slots share 100% of weights
and resident FP8 PLE tables. Each additional slot adds only its fixed Gated DeltaNet recurrent state,
conv1d rings, PLE conv taps, and lazily allocated paged BF16 KV pages and FP8 indexer slabs.

The CPU reference implementation (`Qwen4::decode_slots` and `Qwen4::sample_slots` in
`crates/dluth-model/src/qwen4/model.rs`) defines the oracle for batched decode: stepping `B` independent
slots together produces the same logits and sampled tokens as stepping each slot alone.

## Batched kernels, `lm_head_batch`, and bucketed CUDA graphs

In `CudaQwen4Ops::step_batch_slots` (`crates/dluth-cuda/src/qwen4.rs`), active decoding slots stack into
contiguous `[B, hidden]` batches so every dense BF16 projection (PLE key/value, hyper-connection mix and
inject, fused GDN QKV+z+b+a and output, fused QSA QKV+indexer and output, shared expert, router gate, and
`lm_head`) reads its weight matrix once per sweep. Routed NVFP4 experts use `verify_routed_grouped` across
`B = 2..=8`, deduplicating experts shared by multiple slots in one device-side job build, and fall back to
tensor-core `moe_batch` above 8.

Profiling an early batched pass on a GB10 (`Qwen4-35B-A3B-BE-NVFP4`) showed two main bottlenecks once the
dense projections were batched:

1. Sequential per-slot `lm_head` took 34.0 ms at `B = 8` (40.6% of total sweep time) because the 1.02 GB
   unembedding matrix was read `B` separate times. `Qwen4Ops::lm_head_batch` stacks all active slots' final
   hidden states into one `[B, vocab]` product and handles mixed `Argmax` (batched via `Small::argmax_at`
   into one device sync), uniform unpenalized `TopK`, per-slot penalized `TopK` (respecting per-session
   `presence_penalty` and `</think>` resets), and `Full` vocabulary requests from that single logits buffer.
2. Per-slot GDN and PLE loops issued 1,860 kernel launches per sweep at `B = 8`. Three pointer-table
   kernels (`ple_conv_slots` in `kernels/qwen4_ple.cu`, `gdn_conv_slots` and `gdn_recurrent_gated_norm_slots`
   with coalesced `float4` state loads when `v_dim == 128` in `kernels/gdn.cu`) advance all `B` slots in one
   launch per layer with bit-identical addition order to the single-slot kernels.

For `B = 2..=8`, `step_batch_slots` captures bucketed multi-slot CUDA graphs (`MultiSlotGraphSlot`) keyed
by active slot count, pointer handles, dense/sparse QSA state, and QSA scratch generation. Steady-state
replays upload `[B, hidden]` embeddings, `[B, ple_embed_dim]` PLE rows, and `[B]` device `d_pos` and
`d_rope_pos` vectors (keeping shifted multimodal `rope_delta` independent per slot), then execute the full
48-layer trunk in one `cuGraphLaunch`.

## Scheduling, interleaving, idle-slot affinity, and solo speculation

When `--max-batch` is above 1, `dluth-serve` runs a stepped continuous-batching scheduler (`serve_batched`
in `crates/dluth-serve/src/server.rs` driving `Engine::admit`, `step_batch`, and `cancel_session` in
`crates/dluth-serve/src/engine.rs`):

- **Solo speculation preserved**: Rather than implementing ragged multi-slot speculative verification, slot
  0 keeps full DFlash2 (7 guesses) or MTP (1 guess) speculative decoding whenever it is the only active
  session. When a second request arrives, speculation disables cleanly mid-sequence without invalidating
  main-model state, and automatically resumes once concurrency drops back to one.
- **Bounded prefill/decode interleaving**: Single-prompt prefill already saturates GB10 compute. When no
  sessions are decoding, prefill uses the full `--prompt-batch` (512 by default). While other sessions are
  actively decoding, prefill chunks cap at 256 tokens (`INTERLEAVED_PREFILL_CHUNK`) and run with 4 batched
  decode sweeps between multi-chunk prefill steps (`DECODE_STEPS_PER_PREFILL_CHUNK`), keeping active
  decoders streaming when a long prompt arrives. Admissions with a 100% prefix hit promote directly into
  decode without waiting for the countdown.
- **Zero-copy idle-slot affinity**: Finished sessions (and cancelled prefills when caching is enabled) stay
  live in `SlotState::Idle` on their device slot. Returning turns check warm idle slots first (matching
  token prefix and SHA-256 media spans) and continue in place with zero host restore copies, spilling the
  least recently used idle slot to the host LRU `PrefixCache` only when another conversation needs that slot.
- **Mixed multimodal and text batching**: Image and video prompts chunk along complete
  `<|vision_start|>...<|vision_end|>` boundaries during prefill and then join text sessions in the same
  batched decode sweeps, each slot carrying its own `rope_delta`.
- **Non-blocking per-client I/O**: Active TCP streams use non-blocking buffered writes and peer-disconnect
  probes so a slow or dropped client is cancelled without stalling other active slots.

## Measured on a GB10

### Engine-level batched decode (`Qwen4-35B-A3B-BE-NVFP4`, resident FP8 PLE)

Measured via `real_qwen4_nvfp4_batched_decode_matches_solo_and_benchmarks_on_gb10` on an NVIDIA GB10 with
distinct 64-token prompts per slot (20 decode sweeps after 3 warmup sweeps, batched `lm_head_batch` and
multi-slot CUDA graphs enabled):

| Batch (`B`) | Sweep latency | Aggregate throughput | Per-slot throughput | Scaling vs `B = 1` |
|---|---:|---:|---:|---:|
| `B = 1` | 27.03 ms | 37.0 tok/s | 37.0 tok/s | 1.00x |
| `B = 2` | 27.73 ms | 72.1 tok/s | 36.1 tok/s | 1.95x |
| `B = 4` | 32.05 ms | 124.8 tok/s | 31.2 tok/s | 3.37x |
| `B = 8` | 48.00 ms | 166.7 tok/s | 20.8 tok/s | 4.51x |

At `B = 4`, all four concurrent slots matched solo GPU decode token for token across every checked step.

### End-to-end streaming HTTP concurrency (`--max-batch 8 --draft DFlash2`)

Measured against a live `dluth-cuda serve` process (`--model Qwen4-35B-A3B-BE-NVFP4 --draft
Qwen4-35B-A3B-Dflash2 --context 8192 --max-batch 8 --cache-mb 2048 --prompt-batch 512`, `temperature: 0`,
`reasoning_effort: "none"`, 128 completion tokens per client, SSE streaming). This run ran alongside an
already-resident server on the same GB10 unified-memory pool, so the benchmark server fell back to
positional disk `pread` PLE rather than resident FP8 PLE (representing the lower-bound I/O path):

| Workload | Aggregate decode | Aggregate wall | Per-client decode | p50 TTFT | p99 TTFT | Process RSS |
|---|---:|---:|---:|---:|---:|---:|
| `C = 1` (DFlash2 solo) | 60.6 tok/s | 43.3 tok/s | 60.6 tok/s | 842 ms | 842 ms | 18.0 GiB |
| `C = 2` concurrent | 56.1 tok/s | 52.5 tok/s | 28.6 tok/s | 491 ms | 491 ms | 18.0 GiB |
| `C = 4` concurrent | 87.2 tok/s | 71.1 tok/s | 22.6 tok/s | 1,470 ms | 1,760 ms | 18.1 GiB |
| `C = 8` concurrent | 96.3 tok/s | 66.9 tok/s | 12.8 tok/s | 4,818 ms | 6,161 ms | 18.6 GiB |
| `C = 4` Turn 2 (host LRU restore, 88.9% cached) | - | - | - | 3,150 ms | 3,492 ms | - |
| `C = 4` Turn 3 (live idle-slot affinity, 92.2% cached) | - | - | - | 747 ms | 1,082 ms | - |
| Post-batch `C = 1` (DFlash2 resume) | 62.2 tok/s | - | 62.2 tok/s | 859 ms | 859 ms | 19.1 GiB peak |

Across the run, 4 of 4 concurrent HTTP replies at `C = 4` (64 tokens each, temperature 0) matched their
solo reference replies character for character, zero requests were refused or failed, Turn 3 live idle-slot
affinity cut p50 TTFT by 4.2x compared to host LRU restore (747 ms vs 3,150 ms), and returning to single
concurrency immediately restored 62.2 tok/s DFlash2 drafting.

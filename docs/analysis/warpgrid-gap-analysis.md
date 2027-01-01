# Gap Analysis: Dlúth vs. WarpGrid v1.0.0

**Date:** 2027-01-01
**Dlúth baseline:** `defilantech/dluth` `main` (`v0.1.15`, commit `70a637f2`)
**Reference baseline:** `cglab-public/warpgrid` `v1.0.0` (published 2027-01-01, commit `98c87707`)

This document compares Dlúth against WarpGrid strictly as a feature, operational, and user-experience reference. No code is copied or ported from WarpGrid (note that WarpGrid's GitHub repository metadata reports license `"Other"` even though its `README.md` and `CONTRIBUTING.md` state Apache-2.0). All proposed gaps and follow-up work are designed in Dlúth's own architecture: pure Rust host/serving/orchestration, ahead-of-time compiled GPU kernels, no Python in the engine, CPU reference oracles for every numerical operation, and Kubernetes-native deployment via LLMKube.

Speed numbers are not compared head-to-head unless model, quantization, context length, concurrency, and hardware all match; all mismatched rows are marked **not comparable**.

---

## Summary Scorecard

| Area | Score | One-line verdict |
|---|---|---|
| a. Hardware backends | **Behind** | Dlúth ships AOT GB10 (`sm_121a`) and Strix Halo (`gfx1151`) as separate binaries; no Metal, no multi-SM CUDA (`sm_86`/`sm_89`/`sm_100a`/`sm_120a`), no CDNA 4 (`gfx950`), no single binary. |
| b. Model coverage & readiness | **Behind** | Strong 6-model CPU oracle + GB10 lineup (including 560B Ling-3.3-flash), but Strix Halo serves only NemoChonk and there is no GGUF/EXL3/FITQ2 or small-box model path. |
| c. Serving API | **Behind** | Solid OpenAI `/v1/chat/completions` (streaming, tools, vision, reasoning), but no `response_format` JSON schema, no forced `tool_choice`, no Anthropic `/v1/messages`, minimal `/v1/models` metadata, and missing OpenAI `error.code`. |
| d. Scheduler | **Behind** | Continuous batching (`--max-batch`) exists only for Qwen4 and drops speculation when `batch > 1`; Inkling, DeepSeek-V4.1, Muse-Glimmer, NemoChonk, and Ling-3.3 are single-sequence (`--max-batch 1`). |
| e. Memory | **Behind** | Host LRU snapshots (`--cache-mb`), FP8/FP4 KV on selected models, and disk Engram exist, but no NVMe prefix cache (`--cache-dir`), no generic INT4/INT2 KV, no 3-tier VRAM+RAM+NVMe MoE offload, and no unified-memory stress guard. |
| f. Speculative decoding | **Parity** | Strong native DFlash-2, DSpark (including probabilistic Gumbel-Max), MTP, and O(1) 512K suffix index with lossless verification; behind on batched multi-slot speculation and tree verification. |
| g. Multi-node | **Behind** | Pure-Rust direct-mesh `libibverbs` RoCE v2 + TCP EP/TP works on 3x GB10 (DeepSeek-V4.1 and Ling-3.3, no NCCL), but no pipeline parallelism (PP), no mixed-vendor clusters, and no worker-loss failover or recovery. |
| h. Observability & operations | **Behind** | Clean Prometheus `/metrics`, `/health`, `/idle`, and SIGTERM drain (LLMKube-ready), but no config file (`--config`), no structured JSON logs, no `/status` JSON endpoint, no OTLP traces, no live dashboard, and no local daemon CLI. |
| i. Distribution | **Behind** | Automated GHCR images (`dluth-cuda-gb10`, `dluth-hip-strix-halo`), release binaries for GB10/Strix Halo, and Release Please `CHANGELOG.md`, but no CPU/macOS release binaries, no Homebrew formula, and no multi-arch CUDA packages. |
| j. Quality & correctness | **Ahead** | CPU reference oracles for every model, recorded golden fixtures, `unsafe_op_in_unsafe_fn = "deny"`, and a large mutation-testing gate (`tools/mutants.sh`) in CI. Behind on automated ASan/sanitizers, fuzzing, and published NIAH/quality eval suites. |
| k. Benchmarks | **Behind** | `dluth measure` is a clean client-side tool and `docs/measuring.md` is thorough, but results are hand-edited prose rather than a committed reproducible suite (`suite.toml` + result files + PR regression gate). |
| l. Docs & onboarding | **Parity** | `docs/learning/` (31 chapters) and `AGENTS.md` (CI-tested via `agents_md.rs`) are exceptional, and `docs/llmkube.md` is practical, but there is no `CONTRIBUTING.md`, no per-hardware recipe scripts, and a steeper time-to-first-token for standalone users. |
| m. Community health | **Behind** | Clean templates, DCO, and CODEOWNERS, but zero `good first issue` tickets, no public 1.0 milestone or roadmap visibility, and no external contributor onboarding path. |

---

## Detailed Comparison (a - m)

### a. Hardware Backends

**Score: Behind**

- **WarpGrid (`README.md`, `RELEASE_v1.0.0.md`, `docs/CI.md`):** Ships a single standalone binary (`warpgrid`) compiled from one C++20 codebase across NVIDIA CUDA (`sm_86`, `sm_89`, `sm_120a`, `sm_121a`), AMD ROCm/HIP (`gfx950` CDNA 4 and `gfx1151` RDNA 3.5, plus `gfx1100` in releases), Apple Silicon Metal 4.0 (with Metal 3.1 fallback), Vulkan (`src/vulkan/`), mobile Android/iOS (`RECIPES.md`), and Linux/Windows CPU (`NO_CUDA`) builds.
- **Dlúth (`Cargo.toml`, `README.md`, `AGENTS.md`, `crates/dluth-cuda/build.rs`, `crates/dluth-hip/build.rs`):**
  - Default workspace builds pure-Rust CPU binary `dluth` (`crates/dluth/`).
  - GPU backends are separate crates and binaries (`dluth-cuda` and `dluth-hip`), excluded from `default-members`.
  - `dluth-cuda` compiles AOT strictly for `BUILT_FOR = (12, 1)` (`sm_121a` GB10) and `preflight` refuses any other compute capability. B200 (`sm_100a`) is tracked in `#242`; Ampere/Ada/desktop Blackwell (`sm_86`/`sm_89`/`sm_120a`) are unimplemented.
  - `dluth-hip` compiles AOT strictly for `BUILT_FOR = "gfx1151"` (Strix Halo) and refuses any other AMD architecture (no `gfx950` or `gfx1100`).
  - Apple Silicon Metal (`crates/dluth-metal`) is planned in `#240` (unimplemented).
- **Assessment:** Dlúth's AOT single-arch policy keeps build artifacts small and prevents accidental slow fallbacks, but severely restricts adoption outside GB10 and Strix Halo. Parameterizing CUDA SM targets (with fatbin/multi-arch AOT), adding Metal, and unifying or clearly packaging binaries are major gaps.

### b. Model Coverage and Per-Model Readiness

**Score: Behind**

| Model | Dlúth CPU Oracle | Dlúth CUDA (GB10) | Dlúth HIP (Strix Halo) | Vision / Video | Tools | Reasoning |
|---|---|---|---|---|---|---|
| Qwen3-8B | Yes (`qwen3.rs`) | No | No | No | No | No |
| Inkling 2 Mini | Yes | Yes | No | Text only | Refused (400) | Yes (`effort`) |
| Qwen4-35B-A3B | Yes | Yes (BF16 + NVFP4) | No (`#244`) | Image + Video | Yes | Yes (`<think>`) |
| DeepSeek-V4.1-Flash | Yes | Yes (1-3x GB10, FP8+MXFP4) | No | Image (`ViT`) | Yes (DSML) | Yes (`1..100` / effort) |
| Muse-Glimmer-1.5-30B | Yes | Yes (BF16 + NVFP4/MXFP8) | No (`#244`) | Image + Video | Yes (ATEM) | Yes (Harmony) |
| NemoChonk-Nano-95B | Yes | No | Yes (BF16+MXFP4 / Q8) | Image (Pixtral) | Yes | Yes (`[THINK]`) |
| Ling-3.3-flash (560B) | Yes | Yes (3x GB10 NVFP4) | No | Image + Video | Yes (XML) | Yes (`<think>` + effort budgets) |

- **WarpGrid (`README.md`, `RECIPES.md`, `RELEASE_v1.0.0.md`):** Runs `Qwen4-35B-A3B` (NVFP4, native FP8, FITQ2, Q3/Q2), `Muse-Glimmer-1.5-30B-NVFP4`, `NemoChonk-Nano-95B` and `NemoChonk-Flash-422B` (MXFP4/EXL3/FITQ2), `DeepSeek-V4.1-Flash` (EXL3), `Inkling-2-Mini` (NVFP4/Q3), `Hy4.1-flash` (INT4/FITQ2 + DFly2.1 + vision), `GLM-5.4` (EXL3), `Dory2.0-4B`, plus a portable GGUF engine (Gemma 4, Qwen2/3, DeepSeek-R1/V2/V3, Llama 3, SmolLM3) across CUDA, ROCm, and Metal.
- **Assessment:** Dlúth actually leads on `Ling-3.3-flash` (560B-A25B with 3D video mRoPE + NVFP4 DSpark + EP=3 RoCE v2), and every Dlúth model has a full CPU reference oracle. However, Dlúth's model-to-backend matrix is sparse: Strix Halo only serves NemoChonk, GB10 does not serve NemoChonk, and there is no general GGUF/EXL3/small-box quantization path.

### c. Serving API

**Score: Behind**

- **WarpGrid (`README.md`, `RELEASE_v1.0.0.md`, `RECIPES.md`, `OBSERVABILITY.md`):**
  - OpenAI: `POST /v1/chat/completions` (streaming SSE & non-streaming, tool calls, `reasoning_content`, `cached_tokens`, `min_p`, opt-in DRY, OpenAI `context_length_exceeded` 400 error JSON), `GET /v1/models`, strict JSON Schema structured outputs, custom `--chat-template-file`, generalized ATEM tool-name normalization, 2-tier loop defense (`--loop-action`, `--loop-nudge`).
  - Anthropic: `POST /v1/messages` and `POST /v1/messages/count_tokens` (streaming SSE & non-streaming, tool calls).
  - Auth: `--api-key` / `WARPGRID_API_KEY` accepting both `Authorization: Bearer` and `X-API-Key`.
- **Dlúth (`crates/dluth-serve/src/server.rs`, `crates/dluth-serve/src/api.rs`, `README.md`):**
  - OpenAI: `POST /v1/chat/completions` (streaming SSE & non-streaming, tool calls with `auto`/`none`, `reasoning_content`, `usage.completion_tokens_details.reasoning_tokens`, `usage.prompt_tokens_details.cached_tokens`, inline base64 `image_url`/`input_image`/`video_url`/`video`, `thinking_budget`, `reasoning_effort`, `chat_template_kwargs.enable_thinking`, SSE keepalives) and `GET /v1/models`.
  - Missing: `response_format` (`json_object` / `json_schema`) and forced `tool_choice` (tracked in `#236`), Anthropic `/v1/messages` and `/v1/messages/count_tokens`, `min_p` sampling, OpenAI `error.code` (such as `context_length_exceeded`; `api::error` currently emits only `message` and `type`), `/v1/models` context-length/capability metadata (`api::models` emits only `id`/`object`/`created`/`owned_by`), and `X-API-Key` header support (`DLUTH_API_KEY` supports bearer auth only).
  - Note: Dlúth explicitly refuses unsupported request fields with 400 instead of silently ignoring them (`AGENTS.md`, `api.rs`), which is a strong correctness choice worth keeping.

### d. Scheduler

**Score: Behind**

- **WarpGrid (`README.md`, `RELEASE_v1.0.0.md`, `BENCHMARKS.md`):** Continuous batching up to `--max-slots 8..64` across models and backends, **batched speculative decoding** (packed batched DFlash-2 up to 48-64 slots on CUDA/Metal/ROCm), chunked prefill interleaving, cancel-reclaim before admission (reusing hot KV slot on rapid cancel-and-resend in coding agents, `#479`), and admission throttling under memory pressure.
- **Dlúth (`crates/dluth-serve/src/server.rs`, `crates/dluth-serve/src/engine.rs`, `README.md`, `docs/learning/30-continuous-batching.md`):**
  - Continuous batching (`--max-batch > 1`) exists **only** for Qwen4 (up to 8 slots verified, 256-token prefill chunk interleaving with 4 decode sweeps between chunks, warm idle slot affinity, non-blocking client writes, disconnect cancellation).
  - Speculation (DFlash-2/MTP) automatically pauses on Qwen4 whenever `active_slots > 1` (solo-only).
  - Inkling, DeepSeek-V4.1, Muse-Glimmer, NemoChonk, and Ling-3.3 are strictly single-sequence (`--max-batch 1`, FIFO `--queue 8`, 503 when full; tracked in `#234` and `#241`).
  - No cancel-reclaim-before-admission guarantee for rapid coding-agent retries across all engines, and no fairness scheduling (e.g., shortest-job-first or prefill-vs-decode priority tuning beyond Qwen4's fixed 256-tok/4-sweep cadence).

### e. Memory

**Score: Behind**

- **WarpGrid (`README.md`, `RELEASE_v1.0.0.md`, `docs/SPEC23_HICACHE.md`, `docs/EXPERT_OFFLOAD.md`):**
  - KV quantization: generic shared `bf16` / `fp8` / SealKV `int4_bms` (`--kv-dtype`) + PinForge-NoLU 2-bit KV (`--kv-int2`, 4.47x smaller on Muse-Glimmer) + sparse attention (`--kvqsa-dir`).
  - Paged KV (`RadixPrefixCache`, block-size 64) with 3-tier HiCache (Tier-1 VRAM, Tier-2 pinned host RAM for <=16.5 GiB GPUs with cgroup-aware headroom guard, Tier-3 crash-safe NVMe `--ssd-cache` with multi-dir striping and SHA-256 model fingerprinting).
  - 3-tier VRAM+RAM+NVMe hybrid MoE offload (`--hybrid`, `io_uring` QD=128 + dynamic VRAM cold-expert cache) enabling 35B-422B MoE models on 6-16 GB and 128 GB boxes.
  - Opt-in thermal and unified-memory stress guard (`--max-temp`, `--min-free-mem-gb`).
- **Dlúth (`README.md`, `crates/dluth-serve/src/cache.rs`, `crates/dluth-cuda/src/`, `crates/dluth-hip/src/`):**
  - KV cache: paged BF16 KV on Qwen4, unit-scale NVFP4 global KV (`--kv-cache fp4`) on Muse-Glimmer, packed NVFP4 compressed KV + MXFP4 indexer on DeepSeek-V4.1 (512K in ~96.8 GiB/rank on 3x GB10), packed FP8 shared KV on NemoChonk (1M context in 74 GiB on Strix Halo), and FP8 CSA KV (`--kv-cache fp8`) on Ling-3.3 (512K in ~104.6 GiB/rank on 3x GB10). However, KV quantization is per-model rather than a shared reusable KV module, and there is no INT4/INT2 KV path.
  - Prefix cache: turn-boundary host-RAM LRU (`--cache-mb`) across Qwen4, DeepSeek-V4.1, NemoChonk, and Ling-3.3, with SHA-256 media-span isolation and live in-place reuse; no radix block sharing across diverging prompts and no disk/NVMe persistence across restarts (tracked in `#238`).
  - Offload: disk-backed Engram (DeepSeek-V4.1) and bounded-RSS PLE `pread` (Qwen4) exist, but no VRAM+RAM+NVMe hybrid MoE expert offloading and no thermal/memory stress guard.

### f. Speculative Decoding

**Score: Parity**

- **WarpGrid (`README.md`, `BENCHMARKS.md`, `RECIPES.md`, `RELEASE_v1.0.0.md`):** DFlash-2 (including packed batched DFlash-2 up to 48-64 slots and DFlash-2 over PP), DSpark, DFly2.1, MTP, n-gram suffix lookup (`--spec-ngram`), Gumbo tree verification (`--gumbo-tree`), Rank-256 PCA draft `lm_head` (`--draft-pca-head`), cost-aware `SpecCostGovernor` (`--adaptive-spec`), and opt-in reasoning early stopping (`--pap-ace`).
- **Dlúth (`README.md`, `crates/dluth-serve/src/engine.rs`, `crates/dluth-cuda/src/`, `crates/dluth-hip/src/`):**
  - Lossless exact verification against `--guesses 0` and CPU oracle across every model:
    - Inkling built-in draft head (`--head on|off`).
    - Qwen4 built-in MTP + external DFlash-2 (`--draft`, CUDA Graph captured).
    - Muse-Glimmer external W4A16 NVFP4 DFlash-2 (`block_size = 16`, adaptive `7..=15` guesses).
    - DeepSeek-V4.1 built-in 3-layer DSpark with 1-round Gumbel-Max probabilistic drafting + distributed GPU rejection sampling for `temperature > 0` + adaptive stopping + 15-token n-gram suffix lookup.
    - NemoChonk built-in Shortcut-MoE MTP (Q4_0 draft `lm_head`, calibrated adaptive confidence gating) + 15-token n-gram suffix lookup + GPU near-best candidate filtering for sampled verification.
    - Ling-3.3 external NVFP4 DSpark + O(1) 512K-wide hash-indexed `SuffixIndex` with hybrid DSpark-tail extension + zero-snapshot O(1) KDA replay rollback (`batch = 2..=16`).
- **Assessment:** For single-stream (`c=1`) lossless speculation, Dlúth is at parity (and ahead on 512K-wide hybrid suffix+DSpark and probabilistic Gumbel-Max DSpark verification). Dlúth is behind on **batched multi-slot speculation** (`c > 1`) and cost-aware adaptive bypass across mixed workloads.

### g. Multi-Node

**Score: Behind**

- **WarpGrid (`README.md`, `WARPLINK.md`, `RECIPES.md`):**
  - Tensor Parallelism (`TP=2+` on CUDA over NCCL or GPU-driven direct `libibverbs` RoCE RDMA, `dlopen`-loaded with zero hard link deps).
  - Dense Pipeline Parallelism (`PP`) and MoE Expert Pool (`EP`) via **WarpLink**: cross-vendor heterogeneous clusters (Metal + ROCm + CUDA), `int8`/`fp8` wire activation quantization, multipath hedging, UDP+FEC, RFC 6455 WebSocket proxy traversal, DFlash-2 over PP, 2-microbatch pipelining, and separated boot vs per-step failover timeouts (`--pp-boot-timeout-ms`, `--pp-timeout-ms`).
- **Dlúth (`crates/dluth-cuda/src/rdma.rs`, `crates/dluth-model/src/comm.rs`, `README.md`, `docs/llmkube.md`):**
  - Pure-Rust `EP` + `TP` (`--world-size`, `--rank`, `--master-addr`, `--comm auto|rdma|tcp`) with zero NCCL dependency: direct-mesh `libibverbs` RoCE v2 (dual-rail 3-node triangle topology, Direct-MR zero-copy `RDMA_WRITE_WITH_IMM` AllGather/ReduceScatter, inline control) and TCP fallback. Proven at 3x GB10 for DeepSeek-V4.1 (476 GB) and Ling-3.3 (560B).
  - Missing: Pipeline Parallelism (PP), mixed-vendor clusters (e.g., GB10 + Strix Halo + Mac), multi-node support on `dluth-hip` or single-node-sized models (`Qwen4`/`Muse-Glimmer` `TP=2`), and **worker-loss failover / clean degraded shutdown** (currently a lost worker causes collective errors without automatic re-rendezvous or graceful cluster draining).

### h. Observability and Operations

**Score: Behind**

- **WarpGrid (`OBSERVABILITY.md`, `README.md`, `RELEASE_v1.0.0.md`, `docs/CLI_REFERENCE.md`):**
  - `GET /health`, `GET /status` (live JSON per-slot state, KV occupancy, queue depth, cache ratio, `tok/s`, `mean_a`), `GET /metrics` (Prometheus/OpenMetrics including stress guard and WarpLink metrics), `GET /dashboard` (built-in live UI), opt-in zero-dep OTLP/HTTP JSON trace exporter (`--otlp-endpoint`).
  - Single-source-of-truth CLI + TOML/JSON config file (`--config <path>`, `--print-config` / `--config-check`) with automated two-way parity tests across 181 options (`#485`).
  - Built-in local daemon lifecycle CLI (`start`, `stop`, `restart`, `status`, `list`/`ps`, `logs`).
  - Single-line structured key-value per-request logs on `stderr`.
- **Dlúth (`crates/dluth-serve/src/metrics.rs`, `crates/dluth-serve/src/server.rs`, `crates/dluth-serve/src/cli.rs`, `docs/llmkube.md`):**
  - Strong Kubernetes-native primitives: `GET /health`, `GET /healthz`, `GET /idle` (200/503 idle drain probe wired directly to LLMKube `waitForIdle`), `GET /metrics` (Prometheus 0.0.4 with 12-bucket TTFT histogram up to 300 s, outcome labels, token/cache/guess/timing counters), and clean SIGTERM/SIGINT draining.
  - Missing: config file support (`--config <toml>` with CLI parity tests), structured JSON/key-value logging (currently human-formatted `chat N: ...` lines), `GET /status` live JSON endpoint (slot/KV/cache/queue snapshot), optional OTLP trace export, live telemetry dashboard, and local daemon management (less critical under Kubernetes/LLMKube, but important for bare-metal workstation users).

### i. Distribution

**Score: Behind**

- **WarpGrid (`README.md`, `RELEASE_v1.0.0.md`):**
  - GitHub Releases ship prebuilt tarballs (`darwin-arm64`, `linux-arm64`, `linux-x86_64`, plus backend-specific builds in earlier tags), `SHA256SUMS.txt`, and a Homebrew formula (`warpgrid.rb`).
  - Single binary name (`warpgrid`) across platforms.
- **Dlúth (`.github/workflows/release.yml`, `.github/workflows/release-please.yml`, `.github/workflows/image.yml`, `CHANGELOG.md`):**
  - Automated Release Please semantic versioning and `CHANGELOG.md`, GHCR OCI images (`ghcr.io/defilantech/dluth-cuda-gb10`, `ghcr.io/defilantech/dluth-hip-strix-halo`) with version, commit, and digest outputs, and GitHub Release standalone binaries (`dluth-cuda-*-linux-arm64-gb10`, `dluth-hip-*-linux-x86_64-strix-halo`) with `.sha256` checksums and `ldd` runtime-library checks.
  - Missing: prebuilt CPU/macOS release binaries (`dluth` for `darwin-arm64`, `linux-x86_64`, `linux-arm64` so users can run `dluth measure` or CPU oracle without Rust), Homebrew tap/formula (for `dluth` / future `dluth-metal`), and multi-architecture CUDA release binaries once `#242` lands.

### j. Quality and Correctness

**Score: Ahead (core verification) / Behind (automated evals & fuzzing)**

- **Dlúth (`AGENTS.md`, `.github/workflows/ci.yml`, `tools/mutants.sh`, `tools/golden/`, `Cargo.toml`):**
  - **Every** model starts as a pure-Rust CPU reference oracle (`dluth-kernels` + `dluth-model`), verified against recorded FP32 Python/PyTorch golden fixtures (top-5 log-probs within measured tolerances, exact top-1 token with teacher forcing; 16-bit references refused).
  - **676 mutation patches** in `tools/mutants/` (331 CPU patches run on every PR in CI via `tools/mutants.sh cpu`, plus 304 CUDA and 41 HIP patches) proving tests actually fail when deliberate bugs are planted.
  - Rust memory safety with `unsafe_op_in_unsafe_fn = "deny"`, mandatory `// SAFETY:` comments on every `unsafe` block and GPU FFI call, typed `Result` errors (allocation failure never aborts), and `cargo clippy --all-targets -- -D warnings`.
  - **Gaps:** No CI job runs GPU tests or GPU mutants (`#54`), no GPU-free AOT compile check on PRs (`#233`), 9 stale CUDA mutant patches (`#235`), no fuzzing harness for untrusted model files / HTTP / JSON / tokenizer inputs (`cargo-fuzz` / `proptest`), no sanitizer/race CI (Rust prevents data races in safe code, but unsafe CUDA/HIP FFI and host parsers have no Miri/ASan/fuzz coverage), and no standardized quality eval gate (`gbench`, `HumanEval`, automated multi-depth NIAH suite) committed in-repo.
- **WarpGrid (`RELEASE_v1.0.0.md`, `CONTRIBUTING.md`, `docs/CI.md`, `BENCHMARKS.md`):**
  - Automated `linux-asan`, coverage (`linux-coverage`, `macos-coverage`), `windows-mingw`, `linux-rocm-compile`, and CodeQL in CI; 58-test E2E hardening suite across all 3 GPU platforms; published 6-model quality gate (`gbench`, `TEB 3.3.1 Hardmode`, `HumanEval`, `KL(BF16 || Q)`, multi-depth NIAH).
  - Lacks Dlúth's mutation-testing gate and Rust memory-safety guarantees across the host/parser/HTTP stack.

### k. Benchmarks

**Score: Behind**

- **WarpGrid (`BENCHMARKS.md`, `CONTRIBUTING.md`, `bench/`):**
  - Single source of truth generated from committed `bench/suite.toml` + `bench/results/` via `python3 -m bench.render`.
  - Standardized `make bench-pr` with `quick` and `full` profiles, `p50`/`mean`/`min` reporting, compile-check verification for generated code, and `--baseline` regression gating (>5% regression fails).
  - Clear separation of `cli`, `sse` wall, `pure decode`, and `steady-state` methods, plus staggered multi-session coding-agent benchmarking (`bench/bench_muse_sessions.py`).
- **Dlúth (`crates/dluth-serve/src/measure.rs`, `docs/measuring.md`, `README.md`):**
  - `dluth measure` is a zero-dependency Rust client built into `dluth` that times any OpenAI-compatible server using `--cold`, `--prefix-file`, median reporting, and server `usage` token counts.
  - However, benchmark results are scattered as hand-edited prose across `README.md` and `docs/measuring.md` (1,286 lines), there is no frozen multi-workload suite (prose, code, edit/tool, long-context NIAH, concurrent `c=1..16` / staggered sessions), no machine-readable result archive, and no automated before/after PR regression check.
- **Speed comparison note:** Direct speed comparisons between Dlúth and WarpGrid are **not comparable** from published docs today because every shared model differs in at least one axis:
  - `Muse-Glimmer-1.5-30B-NVFP4` on 1x GB10: WarpGrid v1.0.0 reports `81.01 tok/s` at `~15K` coding-agent ctx, `t=1.0`, `--dflash2 --draft-k 15`, `4x262K` (`RELEASE_v1.0.0.md`); Dlúth `README.md` reports `33.4 tok/s` median at empty ctx / `18.4 tok/s` at 8K (`t=0`, `--kv-cache fp4`, older Dec 24 baseline) -> **not comparable** (different prompt corpus, temperature, KV dtype, and context depth; however, the magnitude strongly suggests Dlúth has substantial headroom on Muse-Glimmer GB10 kernels).
  - `DeepSeek-V4.1-Flash`: WarpGrid reports `2x DGX Spark TP=2` with `EXL3-3.07bpw` (`RELEASE_v1.0.0.md`); Dlúth reports `3x GB10 TP/EP=3` with native FP8+MXFP4 (`README.md`) -> **not comparable** (different node count and quantization).
  - `NemoChonk-Nano-95B` on Strix Halo: Dlúth reports native BF16+MXFP4 and `--linear-quant q8` (`README.md`); WarpGrid `BENCHMARKS.md` headlines report `--prefill-mode fast` (`370.3 tok/s` 16K) and EXL3/DFlash2 recipes (`RECIPES.md`) -> **not comparable** (different precision, prefill mode, and drafter).
  - `Qwen4-35B-A3B` on 1x GB10: Different prompt suites, sampling settings, and dates -> **not comparable** until both are timed side-by-side with `dluth measure` on the same box and checkpoint.

### l. Docs and Onboarding

**Score: Parity**

- **WarpGrid (`README.md`, `RECIPES.md`, `CONTRIBUTING.md`, `docs/CLI_REFERENCE.md`, `OBSERVABILITY.md`):** Executable per-platform/per-model launcher scripts in `recipes/`, dedicated `RECIPES.md` quick matrix, `CONTRIBUTING.md`, `docs/CLI_REFERENCE.md`, and coding-agent client snippets (`omp`, `pi.dev`, Anthropic `curl`). Time-to-first-token for a new user on supported hardware is minutes via prebuilt binary + recipe script.
- **Dlúth (`README.md`, `AGENTS.md`, `docs/learning/` (31 chapters), `docs/adding-a-model.md`, `docs/llmkube.md`, `docs/measuring.md`, `deploy/llmkube/`):**
  - `docs/learning/` is a standout educational asset (31 end-to-end chapters explaining every design decision from scratch).
  - `AGENTS.md` is mechanically verified in CI (`crates/dluth/tests/agents_md.rs`: link resolution, workspace flags, toolchain/MSRV claims, required checks).
  - `deploy/llmkube/` gives copy-paste Kubernetes manifests for 5 models (though Strix Halo manifest needs refresh per `#239`, and Ling-3.3 has no manifest yet).
  - **Gaps:** No `CONTRIBUTING.md`, no standalone non-Kubernetes quickstart recipes per hardware/model (`docs/recipes/`), no generated CLI/env-var reference, and `README.md` has grown dense with long inline benchmark paragraphs that slow down first-time onboarding.

### m. Community Health

**Score: Behind**

- **WarpGrid (`RELEASE_v1.0.0.md`, `.github/`, `CONTRIBUTING.md`):** 10 named milestone contributors credited in `v1.0.0` release notes, YAML issue forms (`.github/ISSUE_TEMPLATE/*.yml`), `SECURITY.md`, `CONTRIBUTING.md`, `docs/COMMUNITY_BENCHMARKS.md`, and a clear `v1.0.0` milestone. (Note: currently 0 open `good first issue` tickets as of 2027-01-01.)
- **Dlúth (`.github/`, GitHub issues/milestones):** Has Markdown issue templates, PR template, `CODEOWNERS`, DCO workflow, and 4 thematic milestones (`Hardware & Model Expansion`, `Engineering Hygiene & CI Hardening`, `Strix Halo Next-Wave Performance`, `Serving & Agentic Capabilities`).
  - **Gaps:** Zero `good first issue` tickets, no `SECURITY.md`, no `CONTRIBUTING.md`, no unified `1.0` readiness milestone/roadmap visible from `README.md`, and 18 open issues skewed heavily toward deep GPU kernel work with no newcomer entry points.

---

## Top 10 Gaps Ranked by User Impact

1. **Multi-architecture CUDA & Apple Silicon Metal backends (`#242`, `#240`, plus `sm_86`/`sm_89`/`sm_120a`):** Locking `dluth-cuda` to `sm_121a` (GB10) and having no Metal backend excludes >95% of workstations, Macs, and discrete NVIDIA GPUs.
2. **Continuous batching across all GPU models + batched speculative decoding (`#234`, `#241`, plus Ling-3.3 and multi-slot DFlash-2/DSpark/MTP):** Only Qwen4 supports `--max-batch > 1`, and speculation turns off whenever `batch > 1`, limiting multi-user/multi-agent throughput.
3. **Structured outputs (`response_format` JSON schema) and forced `tool_choice` (`#236`):** Essential for modern coding agents, tool pipelines, and evaluation harnesses.
4. **Expanded Strix Halo (`dluth-hip`) model coverage (`#244`):** Strix Halo currently serves only NemoChonk-Nano-95B; adding Qwen4-35B-A3B and/or Muse-Glimmer-1.5-30B unlocks the most common 128 GB AMD workstation workloads.
5. **Persistent NVMe prefix cache (`#238`) + shared KV quantization module (`FP8`/`INT4`):** Surviving restarts/session switches without 30-180s cold prefills and shrinking multi-slot 256K-1M KV footprints cleanly across models.
6. **Prebuilt CPU/macOS release binaries, Homebrew distribution, and standalone hardware recipes:** Cuts new-user time-to-first-token from building Rust/CUDA from source down to downloading a binary and running one command.
7. **Config file (`--config`) + CLI parity + `GET /status` + structured JSON logs:** Needed for reproducible, observable bare-metal and Kubernetes operations without sprawling shell scripts.
8. **OpenAI API completeness (`/v1/models` metadata, standard `error.code` including `context_length_exceeded`, `min_p`, optional Anthropic `/v1/messages`):** Prevents subtle client incompatibilities in OpenCode, pi.dev, and OpenAI SDKs.
9. **Reproducible benchmark suite, NIAH/quality eval gate, and GPU CI (`#54`, `#233`):** Replaces hand-edited prose numbers in `README.md`/`docs/measuring.md` with frozen, reproducible, regression-gated numbers and verified quality scores.
10. **Multi-node resilience & flexible parallelism (worker-loss detection/clean shutdown, Pipeline Parallelism for heterogeneous clusters):** Makes multi-node clusters safe for unattended production serving and unlocks mixed-GPU homelabs.

---

## Where Dlúth Is Clearly Ahead (and Should Say So Louder)

1. **Unconditional CPU Reference Oracle for Every Model:** Every single architecture (including 560B Ling-3.3-flash, 476 GB DeepSeek-V4.1-Flash, 95B NemoChonk, 30B Muse-Glimmer, Qwen4, Inkling) has a pure-Rust FP32 CPU reference oracle verified against recorded Python/PyTorch golden fixtures. GPU kernels are checked numerically against the CPU oracle, never trusted on eyeballed output.
2. **Mutation Testing as a Required CI Gate:** Hundreds of deliberate bug patches (`tools/mutants/`, enforced on every PR via `tools/mutants.sh cpu`) mathematically verify that tests actually catch regressions instead of merely achieving line coverage. Very few inference engines of any size run mutation testing in CI.
3. **Rust Memory Safety and Explicit Unsafe Boundaries:** The entire host stack (HTTP server, SSE streamer, safetensors/media/tokenizer/chat-template parsers, prefix cache, scheduler, RDMA orchestration) is safe Rust with zero Python, `unsafe_op_in_unsafe_fn = "deny"`, mandatory `// SAFETY:` invariants, and typed allocation-failure `Result` errors instead of aborts.
4. **Zero-NCCL Pure-Rust Direct-Mesh RoCE v2 RDMA (`EP=3`/`TP=3`):** Direct `libibverbs` dual-rail triangle collectives with zero-copy `RDMA_WRITE_WITH_IMM`, verified at 512K context on 560B Ling-3.3-flash and 476 GB DeepSeek-V4.1-Flash with no NCCL runtime dependency.
5. **LLMKube-Native Operational Design:** First-class `GET /idle` drain probing (`waitForIdle`), SIGTERM graceful drain, Prometheus TTFT histograms up to 300 s, zero-network-egress security posture (refuses remote media URLs, never executes code from model directories), and ready-to-apply `deploy/llmkube/` manifests.
6. **True Open-Source Licensing and Learning Narrative:** Unambiguous Apache-2.0 licensing (`LICENSE`, `Cargo.toml`, OCI labels, DCO) paired with 31 from-scratch narrative chapters in `docs/learning/` and a CI-verified `AGENTS.md`.

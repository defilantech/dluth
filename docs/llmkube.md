# Serving with LLMKube

[LLMKube](https://github.com/defilantech/llmkube) is a Kubernetes operator for self-hosted inference. It
has no Dlúth runtime yet, so Dlúth runs under its `generic` runtime: you give the operator an image and
its arguments, and the operator does the rest (staging the model, the Deployment, the Service, the
probes).

This page covers serving on an NVIDIA GB10 (`dluth-cuda-gb10`) and an AMD Strix Halo (`dluth-hip-strix-halo`).

## State of this page

Verified on a GB10 node with LLMKube:

- **Qwen4-35B-A3B-BE-NVFP4 + DFlash2** (2026-12-07): applied [`deploy/llmkube/qwen4-35b-a3b.yaml`](../deploy/llmkube/qwen4-35b-a3b.yaml)
  against pre-staged weights on a local PVC with `--cache-mb 4096`. The pod reached Ready 32 seconds after
  `kubectl apply` (`25.2 GB` of weights on the device after `19 s`, `262,144` token context, `7` guesses per
  sweep from DFlash2), served `/v1/chat/completions` over the ClusterIP Service, and connected to OpenWebUI
  with reasoning and tool calling enabled.
- **Inkling 2 Mini** (2026-11-25, LLMKube 0.10.19): applied [`deploy/llmkube/inkling-2-mini.yaml`](../deploy/llmkube/inkling-2-mini.yaml)
  as it is in this repository, with only the node name filled in. The operator fetched the five files
  (18.6 GiB) without a token in about four and a half minutes, and the pod was Ready 5 minutes 40 seconds
  after `kubectl apply` (`18.0 GB` of weights on the device 56 seconds after start). Asked from another pod
  through the Service, it answered "Dublin" at 35 tokens per second and wrote 200 tokens of a longer answer
  at 31 tokens per second.

Not run: the key, and a memory limit. That the program needs nothing from the image but the driver's
library is checked by the `image` and `release` workflows on every build.

## What you need

- A cluster with LLMKube 0.10.2 or later (the first release with `stageModel`).
- For GB10: a node of compute capability 12.1 with the NVIDIA device plugin, container runtime, and NVIDIA
  driver 580 or later (which CUDA 13 needs; verified on 580.173). The `dluth-cuda-gb10` image's kernels are
  compiled for `sm_121a` and the server refuses any other architecture.
- For Strix Halo: an AMD Strix Halo (`gfx1151`, 128 GB unified memory) node running Linux with the `amdgpu`
  and `kfd` kernel drivers and a Kubernetes device plugin exposing `/dev/kfd` and `/dev/dri` (such as the AMD
  GPU device plugin or a DRI render device plugin). The `dluth-hip-strix-halo` image's kernels are compiled
  for `gfx1151` and the server refuses any other architecture.
- A node that can pull from `ghcr.io`, or your own registry if you build the image yourself.
- Enough storage in the operator's model cache or a pre-staged PVC for the checkpoint (~19 GB for Inkling 2
  Mini, ~25 GB for Qwen4-35B-A3B NVFP4, ~64 GB for NemoChonk-Nano-95B-A7B-Preview).

## 1. The images

The `image` workflow builds `deploy/Dockerfile.gb10` (`linux/arm64`) and `deploy/Dockerfile.strix-halo`
(`linux/amd64`) when a change to `main` touches the code, either Dockerfile, or the toolchain, and publishes
both to the GitHub container registry (public):

    ghcr.io/defilantech/dluth-cuda-gb10
    ghcr.io/defilantech/dluth-hip-strix-halo

Each `main` build publishes the first 12 characters of its commit and `main`. Pushing a `v*` tag on `main`
triggers the `release` workflow, which publishes that version tag (for example `:v0.1.0`), the 12-character
commit tag, `:latest`, and a GitHub release carrying both standalone binaries (`dluth-cuda` for GB10 and
`dluth-hip` for Strix Halo) and their SHA-256 checksums. Run `dluth-cuda --version` or `dluth-hip --version`
to print `<version> (<commit>)`.

**Version tag vs digest:**

- Use a **version tag** (such as `ghcr.io/defilantech/dluth-cuda-gb10:v0.1.0` or
  `ghcr.io/defilantech/dluth-hip-strix-halo:v0.1.0`) when you want a readable release name to cite in bug
  reports and upgrade deliberately between releases.
- Pin by **digest** (`@sha256:...`) when you need immutable, content-addressed deploys and rollbacks that
  cannot change if a tag is ever moved. Take the digest from the workflow run summary, the GitHub release
  notes, or the package page on GitHub.
- Avoid `:main` or `:latest` in production manifests because they move on every merge or release.

To build the GB10 image yourself on an arm64 machine, from the repository root, with Docker:

    docker build -f deploy/Dockerfile.gb10 --build-arg DLUTH_GIT_SHA=$(git rev-parse --short=12 HEAD) -t <registry>/dluth-cuda-gb10:<tag> .
    docker push <registry>/dluth-cuda-gb10:<tag>

or with Apple's `container` tool on an Apple Silicon Mac, which needs neither Docker nor a Linux machine:

    container build -f deploy/Dockerfile.gb10 --build-arg DLUTH_GIT_SHA=$(git rev-parse --short=12 HEAD) -t <registry>/dluth-cuda-gb10:<tag> .
    container image push <registry>/dluth-cuda-gb10:<tag>

To build the Strix Halo image yourself on an x86_64 machine, from the repository root:

    docker build -f deploy/Dockerfile.strix-halo --build-arg DLUTH_GIT_SHA=$(git rev-parse --short=12 HEAD) -t <registry>/dluth-hip-strix-halo:<tag> .
    docker push <registry>/dluth-hip-strix-halo:<tag>

Build from a fresh checkout. A working copy with gigabytes of build output in `target/` made the
`container` tool spend most of an hour reading the folder before it started, although `.dockerignore`
leaves that folder out of the image.

Neither build needs a GPU. The GB10 image holds `dluth-cuda`, `ffmpeg`, `ffprobe`, and `libibverbs1`, with no
CUDA libraries (the NVIDIA container runtime supplies `libcuda.so.1` from the host driver). The Strix Halo
image holds `dluth-hip`, `ffmpeg`, `ffprobe`, and the minimal ROCm userspace runtime shared libraries
(`libamdhip64`, `libhsa-runtime64`, `libamd_comgr`, `librocprofiler-register`, `libhsa-amd-aqlprofile64`),
which talk directly to the host kernel's `/dev/kfd` and `/dev/dri` devices.

## 2. Apply the Model and the InferenceService

Sample manifests live under `deploy/llmkube/`:

- [`deploy/llmkube/qwen4-35b-a3b.yaml`](../deploy/llmkube/qwen4-35b-a3b.yaml) serves Qwen4-35B-A3B NVFP4
  with optional DFlash2 drafting, continuous batching (`--max-batch`), and `--cache-mb 4096` from a pre-staged PVC.
- [`deploy/llmkube/muse-glimmer-1.5-30b.yaml`](../deploy/llmkube/muse-glimmer-1.5-30b.yaml) serves
  Muse-Glimmer-1.5-30B NVFP4 with DFlash-2 drafting (`--draft`), unit-scale NVFP4 global KV (`--kv-cache fp4`),
  and `--context 262144` on one GB10 node from a pre-staged PVC.
- [`deploy/llmkube/nemochonk-nano-95b.yaml`](../deploy/llmkube/nemochonk-nano-95b.yaml) serves
  NemoChonk-Nano-95B-A7B-Preview (`--context 65536`) on one AMD Strix Halo (`gfx1151`, 128 GB unified memory)
  node using `ghcr.io/defilantech/dluth-hip-strix-halo` from a pre-staged PVC.
- [`deploy/llmkube/inkling-2-mini.yaml`](../deploy/llmkube/inkling-2-mini.yaml) stages Inkling 2 Mini from
  Hugging Face via `stageModel: true`.
- [`deploy/llmkube/deepseek-v41-flash-1214.yaml`](../deploy/llmkube/deepseek-v41-flash-1214.yaml) deploys
  DeepSeek-V4.1-Flash-1214 across 3 GB10 nodes as a `StatefulSet` with `--context 524288`, `--comm rdma`,
  and `RANK`/`WORLD_SIZE`/`MASTER_ADDR`/`MASTER_PORT` environment variables (LLMKube's `generic` runtime does
  not yet implement `MultiNodeArgsBuilder` for `spec.multiNode`).

Replace the `REPLACE_` placeholders (and the image reference, if you built your own), then:

    kubectl apply -f deploy/llmkube/qwen4-35b-a3b.yaml

Applied as it is, the sample leaves the endpoint open to every pod in the cluster. See "A key" below.

What the parts of it do:

- **The Model** names the public checkpoint and the five files the engine reads. The operator downloads
  them into its cache once.
- **`runtime: generic`** with **`stageModel: true`**: the operator mounts the staged files read-only and
  sets `LLMKUBE_MODEL_DIR` in the container. Kubernetes expands `$(LLMKUBE_MODEL_DIR)` in `args`, which is
  how the server is told where its model is. If the variable were missing the server would be given an
  empty path and say so in its log; `kubectl get pod -o yaml` shows the arguments and the environment the
  container got.
- **`args`** are the server's own arguments, as in the README's Serve section. `--listen 0.0.0.0:8080` is
  needed: the default is loopback, which a Service cannot reach.
- **`replicas: 1`** and the **node selector**: one server holds one copy of the weights on one GPU.
- **The probes** ask `/health`. The server listens only after the weights are on the device (about a
  minute once the files are in the page cache), so a pod is never ready before it can answer.

The service then answers `POST http://inkling-2-mini.default.svc:8080/v1/chat/completions`.

## 3. Things to decide

**A key.** If `DLUTH_API_KEY` is set, requests under `/v1/` must send it as a bearer token. The sample has
the `env` entry commented out; it reads the key from a Secret you create. `/health` stays open, so the
probes need no key. LLMKube's own `endpoint.apiKeySecretRef` does not apply to `generic`.

**Memory.** The sample sets no memory request or limit. On the GB10 the device's memory is the machine's
memory: the server holds about 18 GB of weights on the device (the checkpoint is quantized to 4-bit and
8-bit block floats, which is why it is that small), and the checkpoint's files (19 GB) sit in the page
cache while they are read. Run by hand, the process showed 17.9 GB resident. In the cluster, `kubectl top pod`
showed the pod at 341 MiB a few minutes after loading (its figure during loading was not recorded), while
on the node `nvidia-smi --query-compute-apps` listed the process with 19.1 GB. In that reading the weights
on the device were not counted against the pod. So `resources.memory` does not bound the weights: it
bounds only what the pod is charged for on the host side, and the 18 GB comes out of the node's memory
either way. Leave room for it on the node by what else you schedule there. If you do set a limit, this
is one reading on one node, so watch the pod's figure through a load before trusting a small number.
That field sets the request and,
unless `resources.memoryLimit` is given, the limit too.

**What sits in front.** One replica serves one model. Inkling answers one conversation at a time; Qwen4 serves up
to `--max-batch` concurrent conversations (default 1; set `--max-batch 4` or `8` on a GB10 for multi-agent or
multi-user traffic while keeping DFlash2 or MTP speed when only one request is active). Up to `--queue` (default 8)
additional requests wait; beyond that a request gets a 503 at once. Tell a router or gateway in front to retry on
503.

## Draining before a roll

`GET /idle` reports whether the server is busy: 200 with `{"idle": true}` when no reply is being written
and no request waits, 503 with `{"idle": false}` when a reply is in progress or requests wait in the
queue. The body also carries `answering` (replies being written) and `waiting` (requests queued). It is
open like `/health`: no API key, any method, and it is not counted in the request metrics.

The sample manifests set the annotation LLMKube's `generic` runtime reads for this, and turn the wait on:

    metadata:
      annotations:
        inference.llmkube.dev/idle-endpoint: /idle
    spec:
      rolloutPolicy:
        waitForIdle: true

With `waitForIdle`, a pod-template change defers the rollout until every replica answers idle, re-checking
every five seconds; after `idleTimeoutSeconds` (300 by default) the roll proceeds anyway. Set `force: true`
to bypass the check, or raise `idleTimeoutSeconds` for replies longer than five minutes.

On SIGTERM, which is what Kubernetes sends to stop a pod, the server stops accepting new requests, finishes
the ones it has (the reply being written and the queue), and exits cleanly. A pod's
`terminationGracePeriodSeconds` (30 by default) bounds that drain, so a reply longer than the grace period
is cut when the grace period ends.

## Metrics

`GET /metrics` serves the server's numbers in the Prometheus text format 0.0.4, with
`Content-Type: text/plain; version=0.0.4; charset=utf-8`. It is open like `/health`: no API key, and any
method answers it. It reports counts and timings only, never prompt or reply text. The counters live for
the process and reset on restart. `/health`, `/healthz`, `/metrics` and `/idle` are probes, so they are not counted and steady
polling does not dilute the error rate.

| Metric | Type | Meaning |
|---|---|---|
| `dluth_requests_total` | counter | Requests by outcome label: `success` (answered with 200), `refused` (4xx: the request was the client's to fix), `failed` (5xx: something went wrong on this side), `overloaded` (503: the queue or the connections were full, or the server is stopping). Every `/v1/models` and `/v1/chat/completions` request counts once; the `/health`, `/healthz`, `/metrics` and `/idle` probes are not counted. |
| `dluth_requests_waiting` | gauge | Chat requests waiting in the queue; the request being answered is not waiting. |
| `dluth_prompt_tokens_total` | counter | Prompt tokens read. |
| `dluth_completion_tokens_total` | counter | Tokens generated. |
| `dluth_cached_tokens_total` | counter | Prompt tokens reused from a cached conversation prefix. |
| `dluth_guessed_total` | counter | Speculative tokens drafted. |
| `dluth_guessed_accepted_total` | counter | Drafted tokens the model kept. |
| `dluth_prompt_seconds_total` | counter | Seconds spent reading prompts. |
| `dluth_generation_seconds_total` | counter | Seconds spent generating. |
| `dluth_time_to_first_token_seconds` | histogram | From the server starting to answer a request to its first piece of reply, in seconds; queue wait is excluded and shows in `dluth_requests_waiting`. The buckets run to 300 s, so a long prefill is not clamped into `+Inf`. |

Tokens per second is a rate over the counters, so Prometheus computes it. Over the scrape
window that is plain throughput:

    rate(dluth_completion_tokens_total[1m])

Per second of actual generation, which is what the server's own log line reports, divide
by the generation seconds:

    rate(dluth_completion_tokens_total[1m]) / rate(dluth_generation_seconds_total[1m])

Prompt tokens per second reads the prompt counters the same way:

    rate(dluth_prompt_tokens_total[1m]) / rate(dluth_prompt_seconds_total[1m])

A request's position in the time-to-first-token distribution is one `histogram_quantile`
away:

    histogram_quantile(0.95, sum by (le) (rate(dluth_time_to_first_token_seconds_bucket[5m])))

To scrape it, point Prometheus at the Service the manifest created. The port is the InferenceService's
`containerPort`, and the path is `/metrics`:

    scrape_configs:
      - job_name: dluth
        metrics_path: /metrics
        static_configs:
          - targets: ["qwen4-35b-a3b-dluth.default.svc:8080"]

The fields not shown (`scrape_interval` and the rest) land on Prometheus's defaults.

## What does not work yet

- **Autoscaling.** Nothing wires `dluth_requests_waiting` to an autoscaler yet; scale by hand or add a
  HorizontalPodAutoscaler on the gauge `/metrics` serves.
- **Other GPUs.** Each image serves one GPU architecture (`BUILT_FOR` in `crates/dluth-cuda/build.rs` for
  GB10 `sm_121a`, and `BUILT_FOR` in `crates/dluth-hip/build.rs` for Strix Halo `gfx1151`). Other
  architectures have not been tested.
- The limits of the server itself are in the README's Serve section: Qwen4 supports text, inline images, inline
  video, tool calls, and `--max-batch` continuous batching; Inkling is text only and single-sequence; the server
  speaks plain HTTP.

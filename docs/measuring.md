# Measuring a server's speed

`dluth measure` times a chat-completions server from the outside. It works against any server that speaks
the format, so two engines on the same machine can be measured by one method and their numbers compared.

    dluth measure --url http://127.0.0.1:8080 --model inkling-2-mini \
        --prompt "Write a Go program that prints the ten most frequent words on standard input." \
        --runs 3 --max-tokens 512 --cold --case "empty context"

It needs no model and no GPU itself: it is part of the `dluth` program that builds everywhere.

## What it measures

Each question is one streamed request. Two moments are reported, both on the client's clock: when the first
token arrives and when the last one does. Token counts are the server's own (`usage` in the
stream), never a count of chunks, because a server may send several tokens in one chunk.

| Column | What it is |
|---|---|
| first token, s | From sending the request to the first token of thinking or answer |
| prompt tokens/s | Prompt tokens over that wait. The wait also holds the first token's own generation, so this is a floor |
| generated tokens/s | The tokens after the first, over the time from the first token to the last |

Each column of the row is the median over all runs. Requests are sent one at a time.

These are a client's numbers: they include the server's queue and the network. Measure over loopback, on the
machine that serves, to leave the network out. The server's own log gives its own figures per request, and
the two agree to within a few percent on loopback.

## Making a comparison fair

- **The same request to both.** Temperature 0, the same token limit, the same reasoning effort. The effort is
  sent under both names in use (`reasoning_effort` and `chat_template_kwargs.reasoning_effort`).
- **Cold prompts.** `--cold` starts every request with a mark no earlier request had (a timestamp and the
  run's number), before the prefix and the question, so nothing a server kept from an earlier prompt is reused. The reported "reused" count should be 0. Without `--cold` you measure
  reuse, which is a different and also useful number.
- **Context.** `--prefix-file` puts a text before every prompt, to measure with that much context already
  there.
- **Cut answers.** The report says how many answers stopped at the token limit. If some did and some did
  not, the runs did not all generate the same amount.
- **One warm-up request first**, as a separate run of the command that is not counted, so the first measured
  run does not pay for first-use costs. The tool does not do this by itself.
- **Nothing else on the GPU**, and the two servers measured one after the other, not side by side.

A key, if the server wants one, is read from `DLUTH_API_KEY`.

## Dlúth and a baseline on a GB10, 2026-11-26 (UTC)

Both servers ran Inkling 2 Mini from the same checkpoint on the same GB10, one after the other with nothing
else on the GPU, and were measured by the same commands from the same machine, one request at a time.

- **Dlúth**: `dluth-cuda serve` at commit 047e564, context 8,192 tokens, in three settings:
  `--guesses 0` (no guessing), `--head off` (4 guesses per sweep copied from earlier text, the default
  without the head), and `--head on` (2 guesses per sweep from the checkpoint's draft head).
- **Baseline**: vLLM, the build that supports this model
  (`vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e`), started with
  `--max-model-len 131072 --max-num-seqs 8 --gpu-memory-utilization 0.75`, without a drafter and with one
  (`--speculative-config` of 7 tokens, probabilistic). Only one request was ever in flight.
- **Requests**: three questions, 512 generated tokens each (every answer was cut at that limit), temperature
  0, effort high, cold. Before each set, one unmeasured request ("Say hello.", 32 tokens).
- **Context**: empty, or the first 26,000 characters of `docs/learning/01` to `08` of this repository, in
  order, put before each question. Both servers counted the same prompt: 47 or 48 tokens for the questions
  alone, 6,742 or 6,743 with the context.
- **Path**: Dlúth was reached over loopback. The baseline ran in a pod on the machine and was reached at the
  pod's address, so its waits include a virtual network hop that Dlúth's do not. The difference is against
  the baseline, and small beside the numbers below.

The questions:

1. Write a Python function that merges overlapping intervals. Explain it briefly and include tests.
2. Explain how inserting into a B-tree works, then write the insert in Rust.
3. Write a Go program that reads lines from standard input and prints the ten most frequent words.

Empty context, 3 questions asked 3 times each:

| | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|
| Dlúth, no guessing | 0.44 | 109 | 27.6 |
| Dlúth, guesses from the text | 0.43 | 109 | 27.7 |
| Dlúth, draft head | 0.42 | 112 | 36.7 |
| Baseline, no drafter | 0.16 | 289 | 37.6 |
| Baseline, drafter | 0.23 | 209 | 49.4 |

6,742 tokens of context, 3 questions asked once each:

| | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|
| Dlúth, no guessing | 71.8 | 94 | 23.4 |
| Dlúth, guesses from the text | 71.3 | 94 | 22.7 |
| Dlúth, draft head | 71.9 | 94 | 29.5 |
| Baseline, no drafter | 2.5 | 2,689 | 35.5 |
| Baseline, drafter | 2.6 | 2,599 | 50.6 |

On the baseline the first long prompt after a start took about 10 seconds against 2.5 for the later ones;
with three runs the median leaves that one out. With guesses from the text the three long runs spread from
20.9 to 25.1 tokens per second.

What the tables say:

- **Generation without drafting: Dlúth is at 73% of the baseline** at an empty context (27.6 against 37.6)
  and 66% at a long one (23.4 against 35.5). The baseline barely slows with context; Dlúth does.
- **Reading a long prompt is where the gap is widest**: 71 seconds against 2.5, a factor of about 29
  ([#68](https://github.com/defilantech/dluth/issues/68)).
- **Drafting helps both about as much at an empty context, and the baseline more at a long one**: the
  baseline's drafter adds 31% at an empty context and 43% at a long one; Dlúth's draft head adds 33% and
  26%. The server's log shows about 60% of the head's guesses right at both (283 of 455 in one long run).
- **The draft head rows were measured again after a fix.** As first measured the head made a long context
  slower: 16.6 tokens per second with it against 23.4 without, with about 115 of 790 guesses right. Two of
  the head's layers are meant to see only the last 1,024 positions and were seeing the whole text
  ([#69](https://github.com/defilantech/dluth/issues/69)). The other rows are from before the fix, which
  changed nothing they depend on.
- **Guessing from the text gains nothing on these questions**: about 65 of 290 guesses right at an empty
  context, and 80 to 173 of about 470 at a long one.

The server's own log line for each request agrees with the client: for one draft-head run the log says 38.6
tokens per second and the client 38.7.

Two things the tables do not show. With Dlúth's draft head on, the text is the same as with it off; the
baseline's drafter is probabilistic and does not promise that. And whether the baseline applied the
requested effort was not checked.

## Prompt reading after the first change for it, 2026-11-26 (UTC)

The draft head row again, by the same commands on the same machine, after the first change for
[#68](https://github.com/defilantech/dluth/issues/68): prompts read 256 positions per sweep, with the
experts that many positions chose multiplied on the tensor cores (`docs/learning/26`).

| Dlúth, draft head | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|
| empty context, before | 0.42 | 112 | 35.1 and 34.7 |
| empty context, after | 0.33 | 142 | 36.8 and 35.3 |
| 6.7K context, before | 71.9 | 94 | 29.5 |
| 6.7K context, after | 46.7 | 144 | 28.5 |

- **A long prompt is read about 1.5 times as fast.** The baseline's 2.5 seconds is still 19 times away.
  What is left is mostly attention, which this change did not touch.
- **Generation is as it was.** A step of generation runs on the same kernels as before. Its speed moves
  from run to run by more than any difference here (single runs gave 31.8 to 39.3 tokens per second on
  both), so the empty-context rows are from a comparison made for this: the server before the change and
  the server after it, started in turn, twice each, nine runs a time. Medians 35.1 and 34.7 before, 36.8
  and 35.3 after. The long-context row before is the table's above (three runs, 27.0 to 31.2); after, three
  runs gave 28.4 to 30.9.

## Prompt reading after the second change for it, 2026-12-01 (UTC)

The same commands on the same machine, after attention's projections for a wide sweep were multiplied on
the tensor cores (`docs/learning/27`). The baseline was not re-measured; its rows above are from
2026-11-26.

| Dlúth, draft head | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|
| empty context, before | 0.33 | 142 | 36.2 and 35.4 |
| empty context, after | 0.34 and 0.35 | 137 | 36.0 and 35.7 |
| 6.7K context, before | 46.7 | 144 | 28.5 |
| 6.7K context, after | 39.4 | 171 | 30.2 |

- **A long prompt is read about 1.2 times as fast again.** The three long runs took 39.37, 39.27 and
  39.35 seconds to their first token. The baseline's 2.5 seconds is still about 16 times away.
- **Generation is as it was.** A step of generation runs on the same kernels as before. The rows are
  from a comparison made for this: the server before the change and the server after it, started in
  turn, twice each, nine runs a time. Medians 36.2 and 35.4 before, 36.0 and 35.7 after.
- **A short prompt pays a little.** 47 tokens, read in three parts, cost about 14 milliseconds more
  before the first token: 0.33 seconds and 142 prompt tokens a second before, 0.34 and 0.35 seconds and
  137 a second after.
- **What is left is the scores and the values of attention.** Reading 4,096 tokens in sweeps of 1,024
  took 21.9 seconds after the change (`docs/learning/27`), of which attention is 12.6: the scores 6.3
  and the values 3.5, both still sixteen queries at a time on ordinary threads.

## Prompt reading after attention's scores and weighted sums, 2026-12-01 (UTC)

The two trees measured for this in one session, in turn, from a clean build of each, after attention's
scores and its weighted sums went to the tensor cores (`docs/learning/28`). The commands are note 27's; the
"before" rows are this branch's base measured again, not the rows above.

| Dlúth, draft head | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|
| empty context, before | 0.35 | 136.2 | 36.6 |
| empty context, after | 0.35 | 135.6 | 36.5 (nine runs, 33.7 to 39.1) |
| 6.7K context, before | 39.27 | 171.7 | 29.4 |
| 6.7K context, after | 25.25 | 267.1 | 28.3 |

- **A long prompt is read 1.55 times as fast.** The three long runs took 39.27, 39.25 and 39.27
  seconds to their first token before, 25.24, 25.25 and 25.27 after. The baseline's 2.5 seconds is
  still about 10 times away.
- **A short prompt and generation are as they were.** 47 tokens read in three parts cost the same
  0.35 seconds, and a step of generation runs the kernels this change leaves alone. The empty-context
  generated rate is reported as nine runs in turn, because that is what its spread covers.
- **What is left of #68 is smaller.** Reading 4,096 tokens in sweeps of 1,024, attention fell from 14.6
  to 7.8 seconds (`docs/learning/28`); the experts' kernels this change does not touch are about 7.1.

## Prompt reading after two-piece inputs and block tiling, 2026-12-03 (UTC)

The two trees measured for this on the GB10, in turn, from a build of each, after the wide sweeps'
projections took each input as two BF16 values and multiplied a block of rows by a group of vectors
from shared memory (`docs/learning/27`). The commands are note 27's, with the server's
`--prompt-batch 1024` so a prompt is read in sweeps of 1,024; the "before" rows are this branch's
base measured again, not the rows above.

| Dlúth, draft head | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|
| 6.7K context, before | 25.34 | 266.1 | 29.4 |
| 6.7K context, after | 22.58 | 298.5 | 29.0 |
| empty context, before | 0.36 | 131.1 | 35.1 |
| empty context, after | 0.32 | 148.1 | 36.8 |

- **A long prompt is read 1.12 times as fast.** The three long runs took 25.32, 25.34 and 25.38
  seconds to their first token before, 22.57, 22.58 and 22.61 after.
- **The projections themselves fell 2.8 times**, timed on their own by a probe that makes the same
  calls for 4,096 positions in sweeps of 1,024 over 50 layer passes (0.904 to 0.323 seconds), not the
  5 to 8 times the first slice of #68 asked for. An input needs two BF16 values to stay inside the
  real model's `0.02` / `0.1` bar, and the second piece costs about a third of what one piece would
  have saved; the rest needs a bigger K tile or double buffering.
- **A short prompt gains a little too:** 47 tokens are one wide sweep, so its first token went from
  0.36 seconds to 0.32, and 131.1 prompt tokens a second to 148.1. The generated rate was 35.1 and
  36.8, inside the 33.7 to 39.1 spread the section above records for the same path, which is drift
  between runs: generation runs the kernels this change does not touch, and the generated column of
  the long rows is noise for the same reason.

## A fused attention kernel for the wide sweeps, 2026-12-03 (UTC)

Measured on the GB10 with the stage probe of `wide_sweeps_cuda.rs`
(`times_the_attention_stage`): 4,096 positions in sweeps of 1,024, the real model, every
kernel timed on its own, the same token ids on both trees, one tree after the other. The
"before" row is this branch's base measured again, not the rows above.

| attention's stage, 4,096 positions | before | after |
|---|---|---|
| the scores, the softmax and the weighted sums | 3,227 ms, three kernels | 289 ms, one kernel (275 ms) and the split (14 ms) |

- **Attention fell 11.2 times.** A sweep of more than sixteen positions now attends in one
  launch per layer application instead of a launch a part for the scores, another for the
  softmax and another for the values. The issue asked for eight to twelve times; 4,096
  positions in sweeps of 1,024 met it at 289 ms.
- **The stage now reads the history as two FP16 values a head.** Two BF16 values carried
  16 bits and moved the models' bars: the tiny model's wide sweep reached 0.047 of the most
  likely token and 0.40 of the five, past its 0.02 and 0.1, and the real model's draft head
  proposed differently beside a sweep. Two FP16 values carry 22 bits, and the same tests
  measure 0.0042 and 0.036 on the tiny model and draft proposals identical to the batches'.
- **The two-piece copy is written wherever rows are stored.** A sweep of sixteen or fewer
  keeps attention's ordinary kernels, and its rows are read by the next sweep that goes to
  the fused kernel, so the ordinary path writes the copy as well as the float history.

## Qwen4-35B-A3B baseline on a GB10, 2026-12-07 (UTC)

Measured on the GB10 over loopback (`127.0.0.1:8091`) with `dluth-cuda serve --context 32768` at commit
`6c274f78` (`69.7 GB` of BF16 weights uploaded in `115 s`, bounded-RSS PLE `pread`, sequential Gated DeltaNet
prefill baseline before chunked WY prefill). Each request used temperature `0`, reasoning effort `high`,
`--cold` (`0` reused tokens), and `--max-tokens 512` (every answer cut at the limit), after warm-up requests.
Empty context asked the three questions above three times each (`64` to `66` prompt tokens). The 8K and 32K
cases asked question 1 once each with the first `31,500` and `125,000` characters of `docs/learning/*.md`
prepended (`7,878` and `31,995` prompt tokens).

| case | runs | prompt tokens | generated tokens | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|---|---|---|
| empty context | 9 | 65 | 512 | 3.49 | 18.9 | 14.8 |
| 8K context | 1 | 7,878 | 512 | 922.25 | 8.5 | 7.1 |
| 32K context | 1 | 31,995 | 512 | 5,105.27 | 6.3 | 4.6 |

- **Client and server figures agree.** The server log recorded `3.49 s` and `14.8` to `15.1` tokens/s at
  empty context, `922.24 s` and `7.1` tokens/s at 8K, and `5,105.26 s` and `4.6` tokens/s at 32K.
- **Memory stays bounded through 32K.** Available host and device memory on the `121 GiB` unified pool stood
  at `43 GiB` after both the 8K and 32K runs, with the paged BF16 key and value store growing on demand and
  the PLE reader holding flat RSS.
- **This is the pre-chunked BF16 baseline.** Prefill advances one token at a time through Gated DeltaNet and
  scans BF16 indexer keys, which accounts for the long first-token waits and the decode slowdown from empty
  context to 32K. Chunked WY Gated DeltaNet prefill and FP8 indexer compression are tracked in
  [#92](https://github.com/defilantech/dluth/issues/92), and ModelOpt NVFP4 routed experts with resident FP8
  PLE in [#93](https://github.com/defilantech/dluth/issues/93).

## Qwen4-35B-A3B ModelOpt NVFP4 on a GB10, 2026-12-07 (UTC)

Measured on the same GB10 over loopback (`127.0.0.1:8093`) with `dluth-cuda serve --context 32768` on
`BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4` (`23.4 GB` of device weights uploaded in `66 s`, `20.5 GB` FP8 PLE held
resident in unified memory, device-side `router_softmax_topk` eliminating per-layer host waits, same
sequential prefill path as the BF16 baseline). Requests used the same three questions, temperature `0`,
reasoning effort `high`, `--cold`, `--max-tokens 512`, and the same `31,500`-character 8K prefix (`7,878`
prompt tokens) after a warm-up request.

| case | runs | prompt tokens | generated tokens | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|---|---|---|
| empty context | 9 | 65 | 512 | 2.59 | 25.2 | 19.5 |
| 8K context | 1 | 7,878 | 512 | 738.68 | 10.7 | 8.3 |

- **Device weight memory fell 3.0 times.** Device weights dropped from `69.7 GB` (`115 s` upload) to
  `23.4 GB` (`66 s` upload). Available unified memory after the 8K run stood at `68.5 GiB` on the `121 GiB`
  pool, with the `20.5 GB` FP8 PLE table resident and zero per-token disk reads.
- **Empty-context decode rose 32% and 8K decode rose 17%.** Median empty-context generation rose from `14.8`
  to `19.5` tokens/s (`22.4` tokens/s on a 32-token warm-up before hitting the 512-token sparse indexer
  budget) and first-token time fell from `3.49 s` to `2.59 s`. At 8K context, first-token time fell from
  `922.25 s` to `738.68 s` and generation rose from `7.1` to `8.3` tokens/s. Client and server logs agreed on
  every run (`19.3` to `19.7` tokens/s at empty context, `8.4` tokens/s at 8K).
- **Remaining bottlenecks are prefill and core BF16 bandwidth.** Sequential Gated DeltaNet prefill, BF16
  indexer scans at long context, and BF16 `lm_head` dominate the remaining time, addressed next by
  [#92](https://github.com/defilantech/dluth/issues/92) and
  [#80](https://github.com/defilantech/dluth/issues/80).

## Qwen4-35B-A3B ModelOpt NVFP4 with 256K hardening and batched prefill on a GB10, 2026-12-07 (UTC)

Measured on the same GB10 over loopback (`127.0.0.1:8092`) with `dluth-cuda serve` on
`BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4` at the new defaults (`--context 262144`, `--prompt-batch 256`):
chunked parallel WY Gated DeltaNet prefill (`C = 64`), parallel FP8-E4M3 QSA indexer keys (`132 B` per
4-token block), 256-token batched prompt sweeps using `Bf16Tiles` tensor cores and grouped NVFP4 routed MoE
prefill, and single-turn GDN/QSA/PLE state snapshots ([#92](https://github.com/defilantech/dluth/issues/92)).
Requests used the same three questions, temperature `0`, reasoning effort `high`, `--cold`,
`--max-tokens 512`, and the same `31,500`- and `125,000`-character prefixes (`7,868` and `31,982` prompt
tokens) after a warm-up request.

| case | runs | prompt tokens | generated tokens | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|---|---|---|
| empty context | 9 | 65 | 512 | 0.45 | 144.6 | 18.4 |
| 8K context | 1 | 7,868 | 512 | 43.80 | 179.6 | 10.9 |
| 32K context | 1 | 31,982 | 512 | 180.83 | 176.9 | 10.5 |

- **Long-prompt prefill rose 16.9 times at 8K and 28.2 times at 32K.** First-token time fell from `2.59 s` to
  `0.45 s` at empty context, from `738.68 s` to `43.80 s` at 8K (`10.7` to `179.6` prompt tokens/s), and from
  `5,105.27 s` (BF16 baseline) to `180.83 s` at 32K (`6.3` to `176.9` prompt tokens/s). Prompt throughput
  stays flat from 8K to 32K (`179.6` vs `176.9` tokens/s).
- **Long-context decode stays flat from 8K to 32K.** Parallel FP8-E4M3 indexer scoring raised 8K decode from
  `8.3` to `10.9` tokens/s (+31%) and 32K decode from `4.6` (BF16 baseline) to `10.5` tokens/s (2.3 times),
  losing `0.4` tokens/s across a 4x increase in context length.
- **256K default and 512K explicit context fit with large unified-memory headroom.** At `--context 262144`,
  `MemAvailable` stood at `68.7 GiB` after boot and `67.9 GiB` after the 32K run (`28.96 GB` full-context
  device estimate). At `--context 524288`, the server booted in `67 s` (`34.42 GB` full-context device
  estimate, `68.6 GiB` `MemAvailable`) and served a 52-token prompt in `0.37 s`.
- **Multi-turn snapshot reuse avoids re-prefill.** On a two-turn 8K conversation (`reasoning_effort: "off"`),
  turn 1 read `7,837` prompt tokens (`0` cached) in `43.47 s`, and turn 2 reused `7,894` of `7,913` prompt
  tokens from the committed GDN/QSA/PLE snapshot in `0.23 s`.

## Qwen4-35B-A3B ModelOpt NVFP4 with `sm_121a` FP4 MMA and FlashDecoding on a GB10, 2026-12-07 (UTC)

Measured on the same GB10 over loopback (`127.0.0.1:8095`) with `dluth-cuda serve` on
`BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4` at defaults (`--context 262144`, `--prompt-batch 256`) after five
kernel and backend changes: AOT compilation for `sm_121a` (`compute_121a`/`sm_121a`, `BUILT_FOR = (12, 1)`),
3-piece 2-scale residual `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X` for
routed NVFP4 prefill (related to [#80](https://github.com/defilantech/dluth/issues/80)), FlashDecoding
split-K with coalesced 16-byte BF16 loads plus `Matmat` decode projections and cached scratch in QSA, BF16
hyper-connection mixer projections on `Matmat`/`Bf16Tiles`, and vectorized `moe_matvec`. Requests used the
same three questions, temperature `0`, reasoning effort `high`, `--cold`, `--max-tokens 512`, and the same
`31,500`- and `125,000`-character prefixes (`7,868` and `31,982` prompt tokens) after a warm-up request.

| case | runs | prompt tokens | generated tokens | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|---|---|---|
| empty context | 9 | 65 | 512 | 0.25 | 257.2 | 29.9 |
| 8K context | 1 | 7,868 | 512 | 15.48 | 508.3 | 29.6 |
| 32K context | 1 | 31,982 | 512 | 64.40 | 496.6 | 29.3 |

- **Long-prompt prefill rose 2.8 times over batched CUDA-core NVFP4 and 79 times over BF16.** First-token
  time fell from `0.45 s` to `0.25 s` at empty context, from `43.80 s` to `15.48 s` at 8K (`179.6` to `508.3`
  prompt tokens/s), and from `180.83 s` to `64.40 s` at 32K (`176.9` to `496.6` prompt tokens/s; `5,105.27 s`
  on the BF16 baseline).
- **Decode stays flat near 30 tokens/s from empty context through 32K.** Empty-context generation rose from
  `18.4` to `29.9` tokens/s (+63%), 8K generation rose from `10.9` to `29.6` tokens/s (2.7 times), and 32K
  generation rose from `10.5` to `29.3` tokens/s (2.8 times; 6.4 times over the `4.6` tokens/s BF16 baseline).
  FlashDecoding split-K plus coalesced loads cut `qsa_attend` at 8K from `46.3` ms/token to `0.76` ms/token.
- **BF16 mixer projections cut device weight memory to 22.8 GB.** Upload took `71 s` with `69.2 GiB`
  `MemAvailable` after boot and `68.1 GiB` after the 32K run.
- **2-scale 3-piece residual FP4 MMA preserves real-model accuracy.** On a 23-token real prompt, batched
  `sm_121a` MMA matched single-token decode argmax with `0.00020` top-1 and `0.02560` top-5 log-probability
  difference (inside the `0.02` / `0.10` bar).

## Qwen4-35B-A3B ModelOpt NVFP4 with built-in MTP speculative decoding on a GB10, 2026-12-07 (UTC)

Measured on the same GB10 over loopback (`127.0.0.1:8080`) with `dluth-cuda serve` on
`BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4` at defaults (`--context 262144`, `--prompt-batch 256`, `--head on`,
`--guesses 1`). The server loads the checkpoint's built-in BF16 Multi-Token Prediction layer (`mtp.*`),
keeps the MTP sparse-attention cache synchronized across prompt prefill and accepted drafts, verifies
drafted tokens in a single batched pass (`Matmat` + device-side `moe_verify`), and rolls back Gated
DeltaNet, PLE, and QSA staging state on the device with async device-to-device copies whenever a guess is
rejected. Requests used the same three questions, temperature `0`, reasoning effort `high`, `--cold`,
`--max-tokens 512`, and the same `31,500`- and `125,000`-character prefixes (`7,884` and `32,005` prompt
tokens).

| case | runs | prompt tokens | generated tokens | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|---|---|---|
| empty context | 9 | 68 | 512 | 0.29 | 237.4 | 38.6 |
| 8K context | 1 | 7,884 | 512 | 18.00 | 438.1 | 38.9 |
| 32K context | 1 | 32,005 | 512 | 73.95 | 432.8 | 39.0 |

- **Decode rises 29% to 33% over non-speculative NVFP4 and stays flat near 39 tokens/s through 32K.**
  Empty-context median generation rose from `29.9` to `38.6` tokens/s (`36.8` to `39.4` across 9 runs), 8K
  generation rose from `29.6` to `38.9` tokens/s (`228` of `283` guesses accepted, `80.6%`), and 32K
  generation rose from `29.3` to `39.0` tokens/s (`230` of `280` guesses accepted, `82.1%`; `8.5` times the
  `4.6` tokens/s BF16 baseline).
- **One guess per sweep maximizes median throughput on the GB10.** Across the same nine empty-context runs,
  `--guesses 1` measured `38.6` tokens/s median (`37.7` on an earlier run), `--guesses 2` measured `35.5`
  tokens/s (peaking at `45.1` tokens/s on a 48-token coding prompt with `80.6%` acceptance), and `--guesses 3`
  measured around `30.5` tokens/s. Passing `--head off` or `--guesses 0` disables MTP prefill and drafting.
- **Prompt overhead is small and memory headroom stays wide.** Keeping the 1-layer MTP cache warm during
  prefill added `2.5 s` at 8K (`15.48 s` to `18.00 s`) and `9.5 s` at 32K (`64.40 s` to `73.95 s`). Device
  weights rose by `1.7 GB` (`22.8 GB` to `24.5 GB`, uploaded in `70 s`), with `67.4 GiB` `MemAvailable`
  after boot and `66.0 GiB` after the 32K run.
- **Speculative decoding is exact.** On a 48-token real `BE-NVFP4` greedy run
  (`real_qwen4_mtp_speculative_matches_greedy_on_gb10`), MTP drafting produced the exact same token sequence
  as `--guesses 0` with zero leaked device buffers.

## Qwen4-35B-A3B ModelOpt NVFP4 with fused decode kernels and CUDA Graphs on a GB10, 2026-12-07 (UTC)

Measured on the same GB10 over loopback (`127.0.0.1:8096` and `127.0.0.1:8097`) with `dluth-cuda serve` on
`BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4` at defaults (`--context 262144`, `--prompt-batch 256`) in two settings:
`--guesses 0` (no drafting) and `--guesses 1` (built-in MTP head, the default). Changes for
[#44](https://github.com/defilantech/dluth/issues/44): fused BF16 shared-expert and HyperConn kernels with
cross-token weight reuse, cached HyperConn `block_inject` logits, contiguous packed GDN/QSA input projections,
native `sm_121a` PTX `cvt.rn.f16x2.e2m1x2` / `cvt.rn.f16x2.e4m3x2` NVFP4 decoding and batched verify MoE,
fused GDN recurrent step + gated RMS norm with direct register checkpoints, device-side `argmax`, combined MTP
catchup/draft sweeps, and CUDA Graph capture/replay with device-side `d_pos` for both `step_one` and
`verify_batch`. Requests used the same three questions, temperature `0`, reasoning effort `high`, `--cold`,
`--max-tokens 512`, and the same `31,500`-character 8K prefix (`7,882` prompt tokens) after a warm-up request.

| case | runs | prompt tokens | generated tokens | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|---|---|---|
| empty context (`--guesses 0`) | 9 | 65 | 512 | 0.25 | 260.6 | 38.5 |
| 8K context (`--guesses 0`) | 1 | 7,882 | 512 | 15.57 | 506.2 | 35.7 |
| empty context (`--guesses 1`) | 9 | 65 | 512 | 0.28 | 228.3 | 50.5 |
| 8K context (`--guesses 1`) | 1 | 7,882 | 512 | 18.32 | 430.2 | 49.4 |

- **Non-speculative decode rose 29% at empty context and 21% at 8K.** Median `--guesses 0` generation rose
  from `29.9` to `38.5` tokens/s (`38.1` to `38.6` across 9 runs), matching the previous speculative rate
  without drafting, and 8K generation rose from `29.6` to `35.7` tokens/s.
- **Built-in MTP decode crossed 50 tokens/s at empty context and held 49.4 tokens/s at 8K.** Median
  `--guesses 1` generation rose 31% from `38.6` to `50.5` tokens/s (`46.2` to `52.4` across 9 runs), and 8K
  generation rose 27% from `38.9` to `49.4` tokens/s (`236` of `274` guesses accepted, `86.1%`; `7.0` times
  the `7.1` tokens/s BF16 baseline at 8K).
- **Memory headroom and precision are unchanged.** Device weights stood at `24.4 GB` (`--guesses 0`) and
  `24.5 GB` (`--guesses 1`, uploaded in `71 s`), with `67.2 GiB` `MemAvailable` after boot and `66.3 GiB`
  after the 8K run. Every persistent recurrent state stays `f32`, core projections and `lm_head` stay BF16, and
  `real_qwen4_mtp_speculative_matches_greedy_on_gb10` matches `--guesses 0` token for token.

## Qwen4-35B-A3B ModelOpt NVFP4 with DFlash2 block-diffusion drafting on a GB10, 2026-12-07 (UTC)

Measured on the same GB10 over loopback (`127.0.0.1:8098`) with `dluth-cuda serve --draft` on
`BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4` paired with `RadixArk/Qwen4-35B-A3B-Dflash2` at defaults
(`--context 262144`, `--prompt-batch 256`, `--guesses 7`). Changes extending
[#46](https://github.com/defilantech/dluth/issues/46): optional DFlash2 parallel block-diffusion drafter
(`block_size = 8`, 5 dense layers with grouped causal convolution, BF16 sliding-window KV ring, shared target
`lm_head`, and low-rank bilinear candidate selector captured in a CUDA Graph), zero-sync device-side
expert-grouped NVFP4 verify for up to 8 tokens (`moe_nvfp4_build_verify_jobs` / `gate_up_verify_jobs` /
`down_verify_jobs`), 8-checkpoint fused GDN verify with single-launch `gdn_conv_strided`, unrolled register
batch paths in HyperConn, and four-rows-per-warp `Matmat` for `batch` 4 to 8. Requests used the same three
questions, temperature `0`, reasoning effort `high`, `--cold`, `--max-tokens 512`, and the same
`31,500`-character 8K prefix (`7,882` prompt tokens) after a warm-up request, plus one code prompt and one
prose prompt at reasoning effort `off` (`512` tokens each).

| case | runs | prompt tokens | generated tokens | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|---|---|---|
| empty context (`--draft`, effort high) | 9 | 65 | 512 | 0.25 | 260.1 | 64.3 |
| 8K context (`--draft`, effort high) | 1 | 7,882 | 512 | 15.08 | 522.8 | 52.0 |
| code prompt (`--draft`, effort off) | 1 | 71 | 512 | 0.26 | 274.9 | 99.5 |
| prose prompt (`--draft`, effort off) | 1 | 69 | 512 | 0.25 | 277.5 | 47.6 |

- **Empty-context median decode rose 27% over MTP and 67% over non-speculative NVFP4.** Across the nine
  empty-context runs, generation reached `64.3` tokens/s median (`49.9` to `73.3` tokens/s, `4.3` times the
  `14.8` tokens/s BF16 baseline), accepting `325` to `383` guesses per 512-token reply (`2.75` to `4.00`
  committed tokens per sweep).
- **8K prompt reading pays no MTP prefill overhead.** Because DFlash2 taps only the trailing `2,048`-token
  sliding window of the target trunk, 8K first-token time stood at `15.08 s` (`522.8` prompt tokens/s,
  compared with `18.32 s` for MTP and `15.57 s` for `--guesses 0`), and 8K generation reached `52.0` tokens/s
  (`362` of `1,027` guesses accepted, `3.44` tokens per sweep).
- **Acceptance scales strongly on structured code.** At reasoning effort `off` (`512` tokens), the Rust LRU
  cache code prompt ran at `99.5` tokens/s (`93` sweeps, `418` of `646` guesses accepted, `5.51` tokens per
  sweep), while the garbage-collection prose prompt ran at `47.6` tokens/s (`190` sweeps, `321` of `1,327`
  guesses accepted, `2.69` tokens per sweep).
- **Guess depth comparison.** Across single 512-token runs of questions 1 to 3 at effort `high`, `--guesses 7`
  ran at `56.2` ms/sweep (`65.4`, `53.1`, and `70.6` tokens/s) and `--guesses 5` ran at `50.2` ms/sweep
  (`72.9`, `47.0`, and `69.9` tokens/s). Defaulting `--guesses` to `7` (`block_size - 1`) preserves full
  acceptance runs on code while keeping `--guesses` configurable at startup.
- **Memory headroom, snapshots, and exactness are preserved.** Device weights rose by `0.7 GB` to `25.2 GB`
  (uploaded in `77 s`), with `66.6 GiB` `MemAvailable` after boot and `65.3 GiB` after the 8K run. Multi-turn
  snapshot reuse carried `41` of `62` prompt tokens on turn 2 with exact continuation, and
  `real_qwen4_dflash2_matches_greedy_and_measures_acceptance_on_gb10` matches `--guesses 0` token for token
  with zero leaked device buffers.

## Qwen4-35B-A3B parallel boot, fused verify/prefill projections, and optimized WY DeltaNet on a GB10, 2026-12-07 (UTC)

Measured on the same GB10 over loopback (`127.0.0.1:18098`) with `dluth-cuda serve --draft` on
`BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4` paired with `RadixArk/Qwen4-35B-A3B-Dflash2` at defaults
(`--context 262144`, `--prompt-batch 256`, `--guesses 7`). Changes for
[#45](https://github.com/defilantech/dluth/issues/45) and
[#51](https://github.com/defilantech/dluth/issues/51): parallel layer loading in `Qwen4::with_ops`, parallel
expert packing and batched resident PLE loading (`PleIo::open_batch_with_budget`), four-rows-per-block BF16
HyperConn down projection and 8-segment HyperConn up projection for multi-token verify, packed QKV and gate-up
projections in DFlash2, single-launch fused QSA and GDN input projections with device-side split kernels, fused
prefill HyperConn down-block projection with cached inject logits, zero-sync device-side NVFP4 MMA prefill
routing (`moe_nvfp4_build_mma_jobs` and reusable `PrefillScratch`), and shared-memory tiled WY Gated DeltaNet
prefill (`gdn_chunk_prep` and `v_dim`-tiled `gdn_chunk_state_and_out` with reusable `ChunkScratch`). Requests
used the same three questions, temperature `0`, reasoning effort `high`, `--cold`, `--max-tokens 512`, and the
same `31,500`-character 8K prefix (`7,882` prompt tokens) after a warm-up request.

| case | runs | prompt tokens | generated tokens | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|---|---|---|
| empty context (`--draft`, effort high) | 9 | 65 | 512 | 0.18 | 362.7 | 68.7 |
| 8K context (`--draft`, effort high) | 1 | 7,882 | 512 | 10.16 | 775.6 | 60.4 |

- **Server boot dropped 44%.** Uploading `25.2 GB` of NVFP4, BF16, PLE, and DFlash2 weights fell from `77 s`
  to `43 s` (`39 s` without `--draft`, down from `71 s`), with `66.5 GiB` `MemAvailable` after boot and
  `65.1 GiB` after the 8K run.
- **8K prompt prefill rose 48%.** First-token latency at `7,882` prompt tokens fell from `15.08 s` (`522.8`
  prompt tokens/s) to `10.16 s` (`775.6` prompt tokens/s), and empty-context first-token latency fell from
  `0.25 s` (`260.1` prompt tokens/s) to `0.18 s` (`362.7` prompt tokens/s). On a standalone `1,174`-token
  prefill (`--guesses 0`), prompt evaluation reached `945.8` tokens/s cold and `997.7` tokens/s warm.
- **DFlash2 generation rose at both empty and 8K context.** Empty-context median generation rose from `64.3` to
  `68.7` tokens/s (`48.5` to `85.1` across 9 runs, `53.9` to `55.6` ms/sweep), and 8K generation rose from
  `52.0` to `60.4` tokens/s (`129` sweeps, `382` of `897` guesses accepted, `3.97` tokens per sweep).
- **Exactness is unchanged.** Persistent Gated DeltaNet state stays in `f32`, core projections and `lm_head`
  stay BF16, and the real-model NVFP4 batched prefill, MTP, and DFlash2 tests match `--guesses 0` with zero
  leaked device buffers.

## Qwen4-35B-A3B 128-vector BF16 MMA, GQA-tiled sparse attention, 512-token sweeps, and overlapped boot on a GB10, 2026-12-07 (UTC)

Measured on the same GB10 over loopback (`127.0.0.1:18098`) with `dluth-cuda serve --draft` on
`BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4` paired with `RadixArk/Qwen4-35B-A3B-Dflash2` at the new defaults
(`--context 262144`, `--prompt-batch 512`, `--guesses 7`). Changes for
[#45](https://github.com/defilantech/dluth/issues/45) and
[#51](https://github.com/defilantech/dluth/issues/51): 128-vector two-piece BF16 tensor-core matmul
(`bf16_tiles_g128`, 72 registers, halving weight DRAM reads for `n > 64`), 8-warp GQA-tiled sparse attention
(`qsa_attend_gqa8` with shared-memory 16-token KV tiles and a single-`expf` non-maximum fast path), expanded
8,192-slot device-side NVFP4 MMA prefill job builder with `PREFILL_SWEEP = 1024` and `--prompt-batch 512`
default for Qwen4, warp-shuffle reductions and hoisted head constants in `gdn_recurrent_gated_norm`, parallel
per-shard resident PLE reads with `POSIX_FADV_SEQUENTIAL`, overlapped PLE loading and asynchronous
double-buffered GPU weight uploads in `CudaQwen4Ops::new`. Requests used the same three questions, temperature
`0`, reasoning effort `high`, `--cold`, `--max-tokens 512`, and the same `31,500`-character 8K prefix (`7,882`
prompt tokens) after a warm-up request.

| case | runs | prompt tokens | generated tokens | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|---|---|---|
| empty context (`--draft`, effort high) | 9 | 65 | 512 | 0.18 | 362.4 | 63.0 |
| 8K context (`--draft`, effort high) | 1 | 7,882 | 512 | 7.71 | 1,022.8 | 64.6 |

- **Server boot dropped by more than half again.** Loading `25.2 GB` of device weights and `20.48 GB` of
  resident FP8 PLE fell from `43 s` to `19 s` with `--draft` (`17 s` without `--draft`, down from `39 s` and
  from `71 s` before parallel loading). Resident PLE reads dropped from `22.20 s` to `2.72 s` (`7.53 GB/s`)
  and now overlap with GPU weight uploads. `MemAvailable` stood at `66.3 GiB` after boot and `64.6 GiB` after
  the 8K run.
- **8K prompt reading crossed 1,000 tokens/s end to end.** First-token latency at `7,882` prompt tokens fell
  from `10.16 s` (`775.6` prompt tokens/s) to `7.71 s` (`1,022.8` prompt tokens/s, down from `15.08 s` in the
  initial DFlash2 release). On a standalone `7,168`-token prefill (`--guesses 0`), prompt evaluation reached
  `1,138.9` tokens/s at `--prompt-batch 512` and `1,194.6` tokens/s at `--prompt-batch 1024`.
- **8K DFlash2 decode reached 64.6 tokens/s.** With `qsa_attend_gqa8` and warp-reduced
  `gdn_recurrent_gated_norm`, 8K generation rose from `60.4` to `64.6` tokens/s (`121` sweeps, `390` of `846`
  guesses accepted, `4.23` tokens per sweep), while empty-context sweeps ran at `53.7` to `55.3` ms/sweep
  (`49.0` to `74.4` tokens/s across the nine runs, where per-run spread reflects `--cold` timestamp variation in
  DFlash2 acceptance).
- **Exactness is unchanged.** Persistent Gated DeltaNet state stays `f32`, core projections and `lm_head` stay
  BF16, `bf16_tiles_g128` keeps exact two-piece BF16 arithmetic, and the real-model NVFP4 batched prefill, MTP,
  and DFlash2 tests match `--guesses 0` with zero leaked device buffers.

## Muse-Glimmer-1.5-30B ModelOpt NVFP4 initial serving baseline on a GB10, 2026-12-24 (UTC)

Measured on a GB10 over loopback (`127.0.0.1:8088`) with `dluth-cuda serve --context 65536`
on `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`16.6 GB` of device weights and BF16 KV cache loaded in `11 s`,
`sm_121a` BF16 Tensor Core W4A16 NVFP4 prefill GEMM `mg_nvfp4_gemm_tc`, vectorized `uint4` `lm_head`, GPU-side
2-stage `argmax`, no speculative decoding yet). Requests used temperature `0`, reasoning effort `low`, `--cold`,
`--max-tokens 128` (every answer cut at the limit), after one warm-up request, with the first `16,000` and
`31,500` characters of `docs/learning/*.md` prepended for the 4K and 8K cases.

| case | runs | prompt tokens | reused tokens | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|---|---|---|
| empty context | 3 | 170 | 149 | 0.56 | 304.3 | 13.1 |
| 4K context | 1 | 3,992 | 141 | 26.76 | 149.2 | 9.5 |
| 8K context | 1 | 7,520 | 0 | 54.82 | 137.2 | 8.6 |

- **System-prompt prefix reuse works automatically within the sliding window.** Because Muse-Glimmer-1.5 places
  the system prompt before the user message, empty-context and 4K `--cold` runs reused `138` to `149` live
  system-prompt tokens while the live sequence stayed within the 2,048-token sliding window.
- **This is the pre-DFlash-2, pre-FlashDecoding baseline.** Solo decode runs without CUDA Graphs or DFlash-2
  speculation, and the 13 global NoPE layers scan their BF16 KV cache with one warp per head. NVFP4 DFlash-2
  drafting, FlashDecoding split-K, and optional NVFP4 global KV compression are tracked in
  [#197](https://github.com/defilantech/dluth/issues/197).

## Muse-Glimmer-1.5-30B ModelOpt NVFP4 with DFlash-2, `sm_121a` FP4 MMA, and NVFP4 global KV on a GB10, 2026-12-24 (UTC)

Measured on the same GB10 over loopback (`127.0.0.1:8089`) with `dluth-cuda serve` on
`meta-models/Muse-Glimmer-1.5-30B-NVFP4` paired with `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`
(`--draft`, `--kv-cache fp4`, `--context 262144`, `15` guesses per sweep, `18.7 GB` of weights and 256K KV
cache loaded in `15 s`). Changes for [#197](https://github.com/defilantech/dluth/issues/197): 2-stage
`cp.async` Blackwell `sm_121a` `m16n8k64.kind::mxf4nvf4` NVFP4 block-scaled MMA dense GEMM and fused SwiGLU
with `K_TILE = 128` 64-byte LPDDR5X bursts for `B <= 16` draft and verify sweeps, vectorized `uint4` BF16
GEMM for DFlash-2 dynamic convolutions, FlashDecoding split-K attention for `eff_kv >= 512`, W4A16 NVFP4
non-causal DFlash-2 block-diffusion drafter sharing raw target `embed_tokens` and `lm_head`, and
unit-global-scale NVFP4 (`1x16` E2M1 + E4M3 scales, scale `1.0`) global NoPE KV cache (3.56x smaller global
KV). Requests used temperature `0`, reasoning effort `low`, `--cold`, `--max-tokens 256` (every answer cut
at the limit), after one warm-up request, with the same `31,500`-character 8K prefix (`7,520` prompt tokens).

| case | runs | prompt tokens | reused tokens | first token, s | prompt tokens/s | generated tokens/s |
|---|---|---|---|---|---|---|
| empty context (`--draft --kv-cache fp4`, 256K) | 3 | 170 | 149 | 0.33 | 514.0 | 33.4 |
| 8K context (`--draft --kv-cache fp4`, 256K) | 1 | 7,520 | 141 | 31.17 | 241.2 | 18.4 |

- **Empty-context decode rose 2.55 times over the non-speculative baseline.** Median generation rose from
  `13.1` to `33.4` tokens/s (`32.1` to `34.9` across 3 runs, accepting `206` to `210` guesses per 256-token
  reply across `47` to `51` sweeps, up to `5.45` committed tokens per sweep).
- **8K prompt reading rose 1.76 times and 8K decode rose 2.14 times.** First-token time at `7,520` prompt
  tokens fell from `54.82 s` (`137.2` prompt tokens/s) to `31.17 s` (`241.2` prompt tokens/s), and 8K
  generation rose from `8.6` to `18.4` tokens/s (`197` guesses accepted in `60` sweeps, `4.27` tokens per
  sweep).
- **256K context with DFlash-2 fits in `18.7 GB`.** Unit-global-scale NVFP4 global KV cuts the 13 global
  layers' 256K KV allocation from `3.49 GB` (BF16) to `0.98 GB`, and `tiny_muse_glimmer_cuda_nvfp4_global_kv_matches_cpu_oracle`
  matches the CPU oracle within `0.000225` top-1 log-probability.
- **Speculative decoding is exact.** On the real 30B checkpoint (`real_muse_glimmer_30b_cuda_matches_recorded_golden_and_benchmarks_gb10`),
  DFlash-2 matches `--guesses 0` token for token across all 128 generated tokens.

## Muse-Glimmer-1.5-30B ViT-G/14 perception encoder (MXFP8 + W4A16 NVFP4) on a GB10, 2026-12-24 (UTC)

Measured on the same GB10 with `real_muse_glimmer_30b_vision_cuda_parity_and_end_to_end` and
live `dluth-cuda serve --draft --kv-cache fp4 --context 262144` on `meta-models/Muse-Glimmer-1.5-30B-NVFP4`
([#198](https://github.com/defilantech/dluth/issues/198)). The 50-layer 1.8B ViT-G/14 encoder (`1.74 GB` on device:
MXFP8 `attn.{q_proj,k_proj,v_proj,proj}` and `mlp.fc2` via `mg_vit_mxfp8_gemm_tc`, W4A16 NVFP4 `mlp.fc1` via
`mg_nvfp4_gemm_tc`, BF16 `patch_embedding`, `vision_adapter`, and `vision_projection`, plus `head_dim = 96` BF16
Tensor Core FlashAttention `mg_vit_attend_seg_tc_d96`) loads in `4.97 s` (`20.4 GB` total server footprint with
30B LLM, DFlash-2, 256K NVFP4 global KV, and ViT-G/14 in `21 s`).

| Input | Patch grid (`h x w`) | Unmerged patches | Merged vision tokens | ViT-G/14 encode latency (ms) |
|---|---|---|---|---|
| 512 x 512 | `36 x 36` | 1,296 | 324 | 346.2 |
| 1024 x 1024 | `72 x 72` | 5,184 | 1,296 | 1,522.9 |

- **CUDA vs CPU oracle parity.** On synthetic mixed MXFP8 + W4A16 NVFP4 + BF16 models (`tiny_muse_glimmer_vision_cuda_matches_cpu_oracle`),
  GPU matches the FP32 CPU oracle within `0.000023` (`head_dim = 8`) and `0.000033` (`head_dim = 96`, `mg_vit_attend_seg_tc_d96`).
  Across all 50 layers of the real 1.8B ViT-G/14 on a 56x56 image, GPU BF16 Tensor Core output achieves `0.998919`
  cosine similarity against the FP32 CPU oracle.
- **End-to-end multimodal serving and prefix isolation.** Live `dluth-cuda serve` accurately described inline PNG
  images, reused `311/328` live KV tokens on a follow-up turn (`0.16 s` TTFT, `43.0` tok/s with DFlash-2), and
  keyed media spans by SHA-256 so a different image of identical 224x224 dimensions had `0` false prefix reuse.

## Muse-Glimmer-1.5-30B GB10 prefill and decode kernel optimization pass, 2026-12-24 (UTC)

Measured on the same GB10 with `dluth-cuda serve --draft --kv-cache fp4 --context 32768`
(`19.5 GB` total device footprint at 32K context, `20.4 GB` at 256K context, default adaptive `7..=15` guesses per
sweep from DFlash-2, `--prompt-batch 512`, `temperature 0`). Kernel and engine changes over the initial PR #199
baseline (`997b44d2`):

- **Decode (`B <= 16`) 256-byte-burst 3-stage `cp.async` 4-way in-CTA split-K NVFP4 MMA** (`mg_nvfp4_mma_gemm_b16_k128`,
  `mg_nvfp4_mma_gate_up_b16_k128`, `K_TILE = 512`, 16B `cp.async.cg` scale loads, L1/L2 `__ldg` activation reads) plus
  single activation quantization shared across DFlash-2 Q/K/V.
- **Fused Q + K + V + attention-gate projection** (`mg_nvfp4_gemv_b1_qkvg`, `mg_nvfp4_mma_gemm_b16_k128_qkvg`,
  `mg_nvfp4_mma_gemm_m128_k128_qkvg`) concatenating the four matrices into one launch per layer while preserving each
  segment's distinct `weight_scale_2` and destination buffer, eliminating under-occupied `k_proj` / `v_proj` launches.
- **Fused greedy `lm_head` + softcap + per-CTA argmax** (`mg_nvfp4_mma_gemm_b16_k128_argmax` + strided
  `mg_argmax_stage2`) eliminating the `[batch, vocab]` dense logits write/read during greedy verification (`39 MB` ->
  `1.6 MB` DRAM traffic).
- **Single-pass `TILE_B = 16` vectorized BF16 GEMM** (`mg_bf16_gemm_b16`) halving DRAM weight reads on DFlash-2
  grouped-conv `kernel_projection` and candidate selector projections (`9 <= batch <= 16`).
- **Prefill (`B > 32`) 256-thread 2-stage XOR-swizzled dynamic-smem `M = 128, N = 64, K = 128` NVFP4 MMA with
  `ldmatrix.m8n8.x4`** (`mg_nvfp4_mma_gemm_m128n64_k128`, `mg_nvfp4_mma_gemm_m128n64_k128_qkvg`,
  `mg_nvfp4_mma_gate_up_swiglu_n64_k128`, `46,080 B` dynamic smem + max smem carveout + `__launch_bounds__(256, 2)` ->
  2 CTAs/SM = 16 warps/SM on GB10, `126-128` regs, `STACK:0 LOCAL:0`), falling back to `N = 32` for `17 <= B <= 32`,
  with `PREFILL_CHUNK = 1024` (default GPU `--prompt-batch 1024`, GQA-16 `head_dim = 128` split-K scratch bounded to
  32 batch rows) and single-DRAM-read `96 KB` dynamic-smem 3-piece activation quantization
  (`mg_nvfp4_quantize_acts_3p_smem`, `cols <= 24576`) eliminating 2 of 3 `mlp_gated_buf` DRAM reads per layer.
- **Fused post-norm + residual + pre-norm + 3-piece NVFP4 activation quantization** (`mg_post_norm_res_pre_norm_q3p`),
  keeping pre-normed activations in FP32 registers directly into 3-piece NVFP4 quantization and eliminating 104+
  `[batch, 6656]` F32 round-trips and kernel launches per forward pass (including final norm into fused greedy
  `lm_head`).
- **CUDA Graph capture and replay for decode** (`verify_batch_argmax` keyed by `(batch, sliding_splits, global_splits)`
  and `draft_step` keyed by proposal count `want`), feeding updated positions, anchor, and token IDs through packed
  device metadata buffers (`verify_meta_buf`, `draft_meta_buf`) so each decode sweep collapses ~430 kernel launches
  into 2 graph launches.
- **Early-prefill DFlash-2 ingestion skip and adaptive `7..=15` draft width.** Chunks ending at least
  `sliding_window` (`512`) tokens before the end of the prompt skip drafter tap scattering and KV ingestion while
  tracking `valid_from` so cancelled partial prefills cannot reuse incomplete drafter rings. When `--guesses` is not
  set explicitly, `MuseGlimmerEngine` starts at `7` guesses (1 MMA N-tile, `~107-111 ms/sweep`), promotes to `15` when
  `accepted >= 5`, and steps back to `7` when `accepted <= 3`.
- **GQA-16 BF16 Tensor-Core FlashAttention and FlashDecoding split-K** (`mg_attn_prefill_tc_bf16`,
  `mg_attn_prefill_tc_nvfp4`, `mg_attn_decode_tc_split_bf16`, `mg_attn_decode_tc_split_nvfp4`) for `head_dim = 128`,
  `32Q / 2KV` with fused sigmoid output gating and optional device-memory `d_start_pos` for graph replay across all
  context lengths (`1..=262144`).

| Case | Baseline (`997b44d2`) | Pass 3 (`55bfaaa3`) | Pass 4 (2-CTA `ldmatrix` + 1024 chunk + smem quant) | Speedup vs baseline |
|---|---|---|---|---|
| Empty decode, dense prose (`temp=0`, `ms/sweep`) | `15.4 tok/s` (`160.2 ms/sweep`) | `24.7-26.9 tok/s` (`110.4 ms/sweep`) | `24.8-36.4 tok/s` (`106.7-110.0 ms/sweep`) | 1.61-2.36x (`-50+ ms/sweep`) |
| Structured JSON decode (`temp=0`, adaptive `7..=15`) | `n/a` | `55.1-78.4 tok/s` (`102.5-113.2 ms/sweep`) | `55.3 tok/s` (`112.9 ms/sweep`) | adaptive full width |
| 4K-4.8K prefill (`--prompt-batch 1024`) | `14.64 s` (`272.3 tok/s`) | `5.00 s` / `4,666` (`905.6` new / `933.2` E2E) | `4.18 s` / `4,881` (`1,134.7` new / `1,167.7` E2E) | 4.17x |
| 8K-9.3K prefill | `31.40 s` (`239.3 tok/s`) | `9.95 s` / `8,866` (`891.1 tok/s`) | `8.40 s` / `9,281` (`1,104.9 tok/s`) | 4.62x |
| 16K-18.3K prefill | `76.39 s` (`196.9 tok/s`) | `20.17 s` / `17,476` (`866.4 tok/s`) | `16.97 s` / `18,301` (`1,078.4 tok/s`) | 5.48x |
| 16K-18.3K decode (`B <= 16` DFlash-2 verify) | `~290-310 ms/sweep` | `51.7 tok/s` (`112.7 ms/sweep` at 17.5K) | `40.2 tok/s` (`113.6 ms/sweep` at 18.3K) | ~2.6x (flat to 18.3K) |
| 512 x 512 image prompt + ViT-G/14 | `1.56 s` prompt | `1.16 s` prompt (`108.1 ms/sweep`, `36.9 tok/s`) | `1.16 s` prompt (`108.1 ms/sweep`) | 1.34x prompt |

- **Zero accuracy drift.** `real_muse_glimmer_30b_cuda_matches_recorded_golden_and_benchmarks_gb10` matches all 6
  golden tokens with `0.00293` max top-5 log-probability diff (improved from `0.00431`) and `128/128` exact DFlash-2
  token parity (`28.89 tok/s` at `guesses=15`, `29.75 tok/s` at `guesses=7`, `13.44 tok/s` plain B=1 decode).
  `gqa16_hd128_nvfp4_tc_prefill_and_k512_decode_match_cpu_oracle` verifies BF16 sliding and NVFP4 global TC prefill,
  2-CTA XOR-swizzled `ldmatrix` `M = 128, N = 64` MMA, fused `post_norm_res_pre_norm_q3p`, TC split-K decode,
  sliding-window wrap-around, fused QKVG with distinct per-segment `weight_scale_2`, fused greedy `lm_head` + argmax,
  and CUDA graph capture plus replay across advancing `start_pos` against `CpuMuseGlimmerOps` within `0.005` max
  log-probability diff; `nvfp4_quantize_acts_smem_matches_wide_bit_for_bit` verifies `mg_nvfp4_quantize_acts_3p_smem`
  matches `mg_nvfp4_quantize_acts_3p_wide` bit-for-bit at `cols = 24,576`.

## Muse-Glimmer-1.5-30B GB10 Pass 5 decode, top-k verify, and prefill polish, 2026-12-24 (UTC)

Measured on the same GB10 with `dluth-cuda serve --draft --kv-cache fp4 --context 65536` (`19.7 GB`
total device footprint, boot `24 s`, adaptive `7..=15` DFlash-2 guesses, `--prompt-batch 1024`). Changes over Pass 4
(`062c3922`):

- **32-row/CTA (`2` M-tiles/CTA) NVFP4 MMA decode with cross-CTA split-K and max smem carveout**
  (`mg_nvfp4_mma_gemm_b16_k128_m32`, `_m32_splitk`, `_qkvg_m32`, `_softcap_m32`, `_argmax_m32`, `mg_splitk_reduce`,
  `REG:80-84 STACK:0`). Reuses every L1/L2 `__ldg` activation read across 2 M-tiles, requests max smem carveout for
  3 CTAs/SM (`30.3 KB` static smem) across `m32` and `gate_up_b16_k128`, and splits K (`split_k = 2` on `o_proj`,
  `split_k = 4` on `mlp_down_proj` and small draft projections) to eliminate 48-SM tail-wave starvation (`o_proj +
  mlp_down_proj` dropped from `41.47 ms` to `32.22 ms + 0.74 ms` reduce, `verify16_arg` from `105.29 ms` to `97.19 ms`).
- **CUDA-Graphed `verify_batch_topk` (`k <= 64`) and `verify_batch_logits`** (`mg_nvfp4_mma_gemm_b16_k128_softcap_m32`
  + `mg_topk_stage1` + O(k) pointer-merge `mg_topk_stage2`, `REG:40-46 STACK:0`). Default Muse-Glimmer sampling
  (`temperature=1.0, top_p=0.95, top_k=64`) now runs inside a captured CUDA graph transferring `8 KB` instead of
  `12.9 MB` per sweep (`verify16_topk64 = 96.86 ms` vs `115.48 ms` + CPU scan before), matching greedy sweep latency
  within `0.4 ms/sweep` and matching full-vocab `Sampler::pick` bit-for-bit.
- **Coalesced dynamic-smem `mg_post_norm_res_pre_norm_q3p` and `mg_nvfp4_quantize_acts_3p`** (`cols <= 8192`,
  `REG:44-48 STACK:0`). Replaces 64-byte-strided `16 * tid` DRAM loads/stores with coalesced `float4`/`uint2` bursts
  staged through `<= 32 KB` smem (`mg_post_norm_res_pre_norm_q3p` dropped from `67.01 ms` to `41.43 ms` per 1024-token
  prefill chunk; `mg_nvfp4_quantize_acts_3p` dropped from `~12 ms` to `5.73 ms`).
- **2-row/warp `mg_bf16_gemm_b16` (`REG:72 STACK:0`) and drafter/engine polish.** Unrolls `batch <= 16` into registers,
  deduplicates `quantize_acts(d.ing_ctx_buf)` in `ingest_drafter_from_tapped` (10 launches -> 1), and aligns
  `MuseGlimmerEngine::build_prompt` with `Qwen4Engine` so multi-turn follow-ups that omit prior `reasoning` reuse
  100% of the previous turn's KV cache.

| Case | Pass 4 (`062c3922`) | Pass 5 (this pass) | Delta |
|---|---|---|---|
| Greedy prose decode (`temp=0`) | `106.7-110.0 ms/sweep` | `105.1 ms/sweep` (`22.0 tok/s`) | `-2 to -5 ms/sweep` |
| Default sampling prose (`temp=1.0, top_p=0.95, top_k=64`) | `~134-136 ms/sweep` (ungraphed `verify_batch_logits`) | `105.5 ms/sweep` (`21.7 tok/s`) | `-28 to -30 ms/sweep` |
| Greedy JSON decode (`temp=0`, adaptive `7..=15`) | `55.3 tok/s` (`112.9 ms/sweep`) | `87.3 tok/s` (`105.8 ms/sweep`) | `-7.1 ms/sweep` |
| Default sampling JSON (`temp=1.0, top_p=0.95, top_k=64`) | ungraphed `verify_batch_logits` | `90.7 tok/s` (`106.0 ms/sweep`) | matches greedy |
| Multi-turn follow-up omitting `reasoning` | re-prefilled full prior assistant turn | `339/352` tokens reused (`0.10 s` prompt) | 100% prior turn reuse |
| Cold 5.8K prefill (`5,661` new) | `1,134.7 tok/s` new (at 4.8K) | `1,169.6 tok/s` new (`1,198.1` E2E, `4.84 s`) | `+35 tok/s` |
| Cold 11.4K prefill (`11,439` new) | `1,104.9 tok/s` (at 9.3K) | `1,143.9 tok/s` (`10.00 s`) | `+39 tok/s` |
| Cold 22.7K prefill (`22,719` new) | `1,078.4 tok/s` (at 18.3K) | `1,097.5 tok/s` (`20.70 s`) | `+19 tok/s` |
| Long-context decode (22.7K prompt) | `113.6 ms/sweep` (at 18.3K) | `111.4 ms/sweep` (`51.2 tok/s` at 22.7K) | `-2.2 ms/sweep` |
| Real 30B DFlash-2 parity (`guesses=7` / `guesses=15`) | `29.75` / `28.89 tok/s` | `32.37` / `31.07 tok/s` (`128/128` exact) | `+8.8%` / `+7.5%` |

- **Zero accuracy drift.** `real_muse_glimmer_30b_cuda_matches_recorded_golden_and_benchmarks_gb10` matches all 6
  golden tokens (`0.00590` max top-5 log-probability diff, limit `0.02`) and `128/128` exact DFlash-2 parity.
  `gqa16_hd128_nvfp4_tc_prefill_and_k512_decode_match_cpu_oracle` additionally verifies graphed `verify_batch_topk`
  capture and replay match `verify_batch_logits` and `Sampler::pick` bit-for-bit and preserve KV continuity across
  advancing `start_pos` (`0.00589` max logprob diff vs CPU).

## NemoChonk-Nano-95B-A7B-Preview baseline on AMD Strix Halo (gfx1151), 2026-12-28 (UTC)

Measured on an AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, `225 GB/s`
measured STREAM ceiling from `docs/learning/31-strix-halo-backend-and-machine.md`, ROCm `7.2.4`) against
`mistralai/NemoChonk-Nano-95B-A7B-Preview` (`63.33 GB` across 4 consolidated safetensors shards; `60.5 GB` text
backbone uploaded directly into `hipMalloc` with periodic `MADV_DONTNEED` page release so resident memory stays
around `60 GiB` with `60 GiB` available).

- **Implementation:** 16 ahead-of-time Wave32 HIP kernels (`crates/dluth-hip/kernels/nemochonk.hip`) wired into
  `HipNemoChonkOps` and `dluth-hip serve` / `dluth-hip generate`: 3-stream Wide Residuals with fused `extra_update`
  writes, coalesced 16-byte `uint4` BF16 GEMV with fused clamped squared-ReLU, fused GDP Householder-3 recurrent
  update + Mamba2 post-gate per-head RMSNorm, LayerNorm + per-128 UE8M0 FP8 round-trip, DSA indexer + exact top-k
  selection + sparse MQA, device-side normalized-sigmoid score-space bias routing, batched `grid.y = top_k` MXFP4
  and BF16 routed MoE GEMVs with zero host synchronization, and GPU argmax.
- **Accuracy:** `tiny_nemochonk_gpu_matches_cpu_oracle_and_golden` matches `NemoChonkCpu` within `1e-4` max
  logit difference across all golden steps and picks identical top tokens. On the real 95.2B checkpoint,
  `real_nemochonk_gpu_generates_and_measures_throughput` matches the CPU oracle token for token on `"What is the
  capital of France?"` (`effort: low`, greedy), completing the full `[THINK]...[/THINK]` trace and answering
  `"The capital of France is **Paris**."` followed by `</s>`.

| Path | Hardware | Prompt (16 tokens) TTFT | Decode throughput | Effective bandwidth (`9.08 GB/tok` active) |
|---|---|---|---|---|
| CPU oracle (`NemoChonkCpu`) | x86_64 host | `~35 s` | `0.40 tok/s` | `~3.6 GB/s` |
| Strix Halo baseline (`HipNemoChonkOps`) | AMD Strix Halo (`gfx1151`) | `1.07 s` | `18.10 tok/s` (41 tokens) | `~164.4 GB/s` (`73%` of `225 GB/s` ceiling, `45x` CPU) |

- **Remaining headroom:** BF16 dense, GDP, attention, shared-expert, and `lm_head` projections account for
  `8.14 GB/tok` of the `9.08 GB/tok` active footprint (`0.94 GB/tok` is the 10 active MXFP4 routed experts).
  Follow-up work covers HIP Graph decode capture, MXFP8 quantization of BF16 linear projections with
  `qscale_weight`, and the 30-layer vision encoder (#207).

## NemoChonk-Nano-95B-A7B-Preview batched prefill and 3-token MoE MTP on AMD Strix Halo (gfx1151), 2026-12-28 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 128 GB unified LPDDR5X, `225 GB/s`
STREAM ceiling, ROCm `7.2.4`) against `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`128` greedy tokens on a
33-token coding prompt, `effort: low`, after a 4-token warm-up). Changes over the `3c23a0d3` baseline:

- **Batched Wave32 BF16 matmul (`nemochonk_matmul_bf16`, `BT = 16`, specialized `nb = 2, 3, 4, 8, 16`) and
  batched MoE/DSA/Wide-Residual kernels** sharing one BF16 weight load across up to 16 prompt tokens or `1 + K`
  verification tokens.
- **Built-in 1-layer depth-3 Shortcut-MoE MTP drafter (`HipMtpState` / `CpuNemoChonkOps`)** with zero host
  sync between autoregressive draft steps, GDP recurrent+conv state snapshots and rollback on partial
  acceptance, and slot-0 MTP KV reuse on `commit_verified`.
- **Exact parity:** `tiny_nemochonk_gpu_mtp_and_speculative_match_cpu_oracle` matches CPU MTP logits within
  `1e-4` and rolls back GDP/DSA/MTP states across partial acceptance `0, 1, 2`. On the real 95.2B model,
  `guesses = 1, 2, 3` match `guesses = 0` on all `128/128` generated tokens.

| Case | Sweeps (128 tok) | Accepted / Drafted | TTFT / Prompt rate | Decode throughput | Latency / sweep | Speedup vs plain |
|---|---|---|---|---|---|---|
| Plain decode (`guesses = 0`, batched prefill) | `128` | `0 / 0` | `0.38 s` (`87.7 tok/s`) | `18.04 tok/s` | `55.4 ms` | `1.00x` |
| MTP `guesses = 1` | `74` | `54 / 73` (`74.0%`) | `0.38 s` | `24.96 tok/s` | `69.7 ms` | `1.38x` |
| MTP `guesses = 2` | `61` | `67 / 118` (`56.8%`) | `0.38 s` | `24.28 tok/s` | `87.2 ms` | `1.35x` |
| MTP `guesses = 3` (default) | `51` | `77 / 148` (`52.0%`) | `0.38 s` | `25.45 tok/s` | `99.8 ms` | `1.41x` |
| Batched prefill (`250` tokens, `--prompt-batch 32`) | - | - | `2.68 s` (`93.2 tok/s`) | - | - | `~6x` vs single-token |

## NemoChonk-Nano-95B-A7B-Preview Pixtral vision encoder on AMD Strix Halo (gfx1151), 2026-12-28 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 128 GB unified LPDDR5X, ROCm `7.2.4`)
against `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`real_nemochonk_gpu_vision_understands_synthetic_image`):

- **Implementation:** 30-layer Pixtral ViT (`patch_conv`, `ln_pre`, 2D complex RoPE, streaming online-softmax
  bidirectional multi-head attention, SwiGLU FFN, `pre_mm_projector_norm`), channel-outer spatial
  `PatchMerger`, and `VisionLanguageAdapter` (`w_in -> gelu_tanh -> w_out`) across both the CPU oracle
  (`CpuNemoChonkVision`) and ahead-of-time Wave32 HIP kernels (`HipNemoChonkVision`), plus mixed text+image
  batched prefill, multimodal `NemoChonkEngine` with SHA-256 media-aware exact-prefix reuse, and `--image`
  in `dluth` and `dluth-hip`.
- **Staged unified-memory weight upload:** `HipDevice::upload_staged_at` and `upload_staged_slices` stage
  weights through a single reusable 16 MiB pinned host buffer alongside `POSIX_FADV_DONTNEED`, keeping host
  `RssFile` at `~228 MiB` (down from `55.6 GiB`) while loading both the vision encoder and the 60.5 GB text
  backbone on 121 GiB unified memory.
- **Accuracy & latency:** `tiny_nemochonk_cpu_vision_and_multimodal_match_reference` and
  `tiny_nemochonk_gpu_vision_and_multimodal_match_cpu_oracle` match within `1e-4` (including post-multimodal
  MTP drafting). On the real 95.2B checkpoint, `HipNemoChonkVision` encodes a `256x256` test image (`20x20`
  patches, `100` merged image tokens) in **`581.6 ms`**, followed by `139`-token multimodal prefill and `62`
  tokens of 3-token MTP speculative decode (`39/69` accepted, `3.81 s` total) accurately identifying `"A red
  square centered on a solid blue background."`.

## NemoChonk-Nano-95B-A7B-Preview WMMA prefill and HIP Graph decode on AMD Strix Halo (gfx1151), 2026-12-28 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, `225 GB/s`
STREAM ceiling, ROCm `7.2.4`) against `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`128` greedy tokens on the
same 33-token coding prompt, `effort: low`, after a 4-token warm-up, plus `250`-token and `991`-token cold
prefill prompts). Target weights remain exact BF16 and MXFP4; only the MTP drafter's `lm_head` is quantized to
Q8_0 (strictly verified against the exact BF16 target).

- **Decode optimizations:** HIP Graph capture and device-position (`d_pos`) replay for `B = 1` decode, MTP
  drafting, and `1 + K` verification; fused `w_qkvgdb` (GDP), `w_qkvk` (DSA), and `w_gate_down` (MoE)
  projections; 2x K-unrolled `nemochonk_matvec_bf16`; compacted active-expert `nemochonk_moe_mxfp4_grouped`
  (`BT = 4`); batched `nemochonk_dsa_sparse_mqa_dpos`; 2-stage parallel `argmax`; and Q8_0 MTP draft `lm_head`.
- **Prefill optimizations (`--prompt-batch 1024`):** vectorized FP32-to-BF16 activation pre-casting
  (`nemochonk_f32_to_bf16`); software-pipelined RDNA 3.5 BF16 WMMA (`nemochonk_matmul_bf16_wmma`, `BM = 128`,
  `BN = 64`, `BK = 64`, 109 VGPRs, 0 spill, L2-friendly `(batch/128, rows/64)` grid); load-balanced
  software-pipelined MXFP4 grouped MoE WMMA (`nemochonk_moe_mxfp4_grouped_wmma`, `BM = 32`, `BN = 128`,
  `BK = 64`, 73 VGPRs, 0 spill, 1 thread per 32-weight MXFP4 block with `uint4` loads, BF16 `exp_mid`
  intermediate); `float4`-vectorized split-row GDP prefill (`nemochonk_gdp_prep_prefill` +
  `nemochonk_gdp_prefill_split` + `nemochonk_gdp_post_norm_batch`) and register sliding-window
  `nemochonk_gdp_conv1d_silu_prefill`; 16-wave shared-KV `nemochonk_dsa_mqa_prefill`; `O(seq_len)` 4-pass
  radix top-k (`dsa_select_topk_radix_256`) with exact lowest-index tie-breaking plus batched `>2K` sparse
  DSA prefill (`nemochonk_dsa_indexer_scores_batch`, `nemochonk_dsa_select_topk_batch`,
  `nemochonk_dsa_mqa_selected_batch`); and 1-pass register `wide_read_rmsnorm_batch` + shared-weight
  `wide_write_batch`.
- **Exact parity:** `tiny_nemochonk_gpu_matches_cpu_oracle_and_golden`,
  `tiny_nemochonk_gpu_mtp_and_speculative_match_cpu_oracle`,
  `tiny_nemochonk_gpu_vision_and_multimodal_match_cpu_oracle`, and
  `nemochonk_gpu_prefill_fast_paths_match_cpu_oracle` all pass against the CPU oracle, and on the real 95.2B
  model `guesses = 1, 2, 3` match `guesses = 0` on all `128/128` generated tokens.

| Case | Baseline (PR #215) | Optimized (`gfx1151` WMMA + HIP Graphs) | Speedup |
|---|---|---|---|
| Plain decode (`guesses = 0`, 128 tok) | `18.04 tok/s` (`55.4 ms/sweep`) | **`19.47 tok/s`** (`51.4 ms/sweep`) | `1.08x` |
| MTP `guesses = 1` (128 tok, `55/72`, `76.4%`) | `24.96 tok/s` (`69.7 ms/sweep`) | **`27.50 tok/s`** (`64.2 ms/sweep`) | `1.10x` (`1.41x` vs plain) |
| MTP `guesses = 2` (128 tok, `69/115`, `60.0%`) | `24.28 tok/s` (`87.2 ms/sweep`) | **`29.27 tok/s`** (`74.8 ms/sweep`) | `1.21x` (`1.50x` vs plain) |
| MTP `guesses = 3` (128 tok, `78/145`, `53.8%`) | `25.45 tok/s` (`99.8 ms/sweep`) | **`30.67 tok/s`** (`84.5 ms/sweep`) | `1.21x` (`1.58x` vs plain) |
| TTFT (33-token prompt) | `0.38 s` (`87.7 tok/s`) | **`0.19 s`** (`171.5 tok/s`) | `2.00x` |
| Batched prefill (`250` tokens) | `2.68 s` (`93.2 tok/s`) | **`0.38 s`** (`658.3 tok/s`) | `7.06x` |
| Batched prefill (`991` tokens, `--prompt-batch 1024`) | - | **`0.88 s`** (`1,125.4 tok/s`) | `12.08x` vs `93.2` |
| Cold 8K prefill + MTP decode (`8,101` prompt tok, `128` gen, `>2K` sparse DSA) | - | **`9.25 s`** (`875.8` prompt / **`27.7`** gen tok/s) | `O(seq_len)` radix top-k |
| Pixtral vision encode (`20x20` patches, `100` tokens) | `581.6 ms` (PR #216) | **`183.5 ms`** (`2.18 s` end-to-end vs `3.81 s`) | `3.17x` (`1.75x` e2e) |

## NemoChonk-Nano-95B-A7B-Preview long-context packed FP8 DSA, WMMA indexer, and >2K HIP Graphs on AMD Strix Halo (gfx1151), 2026-12-28 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, ROCm
`7.2.4`) serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` at full **`--context 1048576` (1M tokens)**,
`--guesses 3`, and `--prompt-batch 1024`. Changes over PR #217:

- **Native packed FP8-E4M3 + UE8M0 DSA cache (`nemochonk_dsa_cache_write_fp8_128`, `nemochonk_dsa_sparse_mqa_dpos_fp8`,
  `nemochonk_dsa_mqa_shared_fp8`):** stores `k`, `v`, and `idx_k` natively as 1-byte E4M3 codes plus per-128
  UE8M0 scales whenever `fp8_kv_cache` / `fp8_indexer` is enabled (bit-exact with the previous FP8
  round-trip). Cuts the 1M-context DSA cache footprint by ~`17 GB` (`73 GiB` total unified memory used,
  `47 GiB` available at `--context 1048576`) and fits `2,048` sparse KV rows (`1.08 MB`) inside the 4 MB L2
  cache.
- **RDNA 3.5 BF16 WMMA tiled DSA indexer (`nemochonk_dsa_indexer_scores_wmma`, `91` VGPRs, `0` spill):**
  groups `4` consecutive tokens x `4` indexer heads (`n_heads == 4, head_dim == 128`) into one `16x128`
  coalesced LDS query tile, reads each `64`-key packed FP8 tile once into LDS (`E4M3 * UE8M0` is lossless
  in BF16), and computes `4` tokens x `16` keys per wave in `8` WMMA instructions with zero cross-wave
  reduction. Supports both prefill (`64` tokens/block) and persistent grid-strided `d_pos` HIP Graph mode
  (`160` blocks, `128` threads).
- **Zero-contention vectorized radix top-k + 2-stage 8-way `d_pos` selection (`nemochonk_dsa_select_topk_dpos_s1`
  + `nemochonk_dsa_select_topk_dpos`, `38` VGPRs, `0` spill):** per-wave `sh_hist[8][256]` histograms with a
  uniform-wave fast path, vectorized `float4` loads, zero-barrier Pass 5 when no threshold ties occur
  (retaining exact lowest-index tie-breaking when ties exist), and 8-way Stage-1/Stage-2 parallel reduction
  across 32 CUs for `b = 4` verify.
- **Full `>2K` HIP Graph capture (`graph_decode_sparse`, `graph_verify_sparse`, `graph_draft_sparse`):**
  eliminates the `>2,048` host-launch cliff for target decode, `1 + K` verification, and MTP drafting across
  all context lengths up to 1M.
- **250K kernel micro-benchmark (`bench_dsa_long_context_kernels_250k`, 9 DSA layers combined):**
  - `b = 4` verify sweep DSA at `250K`: **`5.75 ms`** total (`1.66 ms` WMMA indexer + `2.08 ms` 2-stage
    radix top-k + `2.01 ms` packed FP8 sparse MQA).
  - `1,024`-token prefill DSA at `250K`: **`529.8 ms`** total (`135.7 ms` WMMA indexer + `205.5 ms` radix
    top-k + `188.5 ms` shared-KV FP8 MQA).

| Case (`--context 1048576`, `--guesses 3`, `--prompt-batch 1024`) | Before (PR #217, FP32 DSA cache) | After (packed FP8 + WMMA indexer + >2K HIP Graphs) | Speedup |
|---|---|---|---|
| Cold 8K prefill (`8,097` tok, exact `LONG_CTX_OK`) | `9.06 s` (`894.4 tok/s`) | **`8.76 s`** (`924.7 tok/s`) | `1.03x` |
| Cold 136K prefill (`135,829` tok, `0` cached) | `324.59 s` (`418.5 tok/s`) | **`165.49 s`** (`820.8 tok/s`) | **`1.96x`** |
| Decode at 136K context (`128` tok, `85/124` accepted) | `20.4 tok/s` (`~110 ms/sweep`) | **`31.4 tok/s`** (`94.8 ms/sweep`) | **`1.54x`** |
| Cold 256K prefill (`255,855` tok, `0` cached, exact `NEEDLE_250K_OK`) | `~153 tok/s` incremental at 246K | **`336.00 s`** (**`761.5 tok/s`** avg across 256K) | **`~4-5x` at 250K** |
| Decode at 256K context (`70` tok, `44/75` accepted) | `17.5 tok/s` (`126.1 ms/sweep`) | **`27.7 tok/s`** (`97.1 ms/sweep`) | **`1.58x`** |
| Unified memory footprint (`1M` context loaded) | `~87 GiB` (`~34 GiB` free) | **`73 GiB`** (`47 GiB` free) | **`~14-17 GiB` saved** |

## NemoChonk-Nano-95B-A7B-Preview batch-4096 prefill, L2-swizzled WMMA, and 8-lane MoE decode on AMD Strix Halo (gfx1151), 2026-12-29 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, ROCm
`7.2.4`) serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `--context 1048576` (1M tokens),
`--guesses 3`, and the new default `--prompt-batch 4096` (target weights remain exact BF16 and MXFP4).
Changes over PR #218:

- **4x larger prefill chunks (`MAX_GPU_BATCH = 4096`, default `--prompt-batch 4096`) with BF16 `exp_mid`
  sizing:** raises average MoE routing occupancy from ~`20` to ~`80` tokens per expert, cutting MXFP4
  expert DRAM traffic per token by ~`2.1x` while sizing MXFP4 `exp_mid` in BF16 (saving `335 MB`,
  leaving `45 GiB` available at 1M context).
- **L2-swizzled `BM=128, BN=128, BK=64` BF16 WMMA (`nemochonk_matmul_bf16_wmma_128`, `169` VGPRs, `0`
  spill) and `GROUP_M = 4` swizzling on `nemochonk_matmul_bf16_wmma`:** groups 4 M-tiles (512 tokens)
  while sweeping N to eliminate L2/MALL thrashing at `batch = 4096`, sustaining `38-41 TFLOPS` across
  FFN, GDP, and DSA projections (`1.8x-3.2x` faster than unswizzled `128x64x64` at `batch = 4096`).
- **Batch-adaptive `BM=64` and `BM=128` MXFP4 grouped MoE WMMA (`nemochonk_moe_mxfp4_grouped_wmma_m64`,
  `96` VGPRs, `0` spill; `nemochonk_moe_mxfp4_grouped_wmma_m128`, `155` VGPRs, `0` spill):** dispatches
  `tile_m = 32` (`48..1279`), `tile_m = 64` (`1280..2559`), and `tile_m = 128` (`>= 2560`) with inactive
  M-strip skipping, dropping 29-layer MoE prefill from `0.379 ms/tok` (`batch = 991`, `BM = 32`) to
  `0.177 ms/tok` (`batch = 4046`, `BM = 128`, **`2.14x` faster**).
- **Prefix-split and `256`-token sparse DSA prefill (`DSA_PREFILL_SUB_CAP = 256`):** routes any
  `pos < topk` prefix directly through contiguous `nemochonk_dsa_mqa_shared_fp8` and raises sparse
  sub-batches from `64` to `256` tokens so all 40 CUs stay saturated.
- **8-lanes-per-row narrow-K and ALU-prefetched MoE decode (`nemochonk_moe_mxfp4_grouped_8l` +
  `nemochonk_moe_mxfp4_grouped`):** eliminates idle SIMD lanes on `w1` (`cols = 768`, 24 MXFP4 blocks =
  3 blocks/lane with 8 lanes/row, `warp_sum8`, 2x `uint4` prefetch) and uses 2x prefetch plus branchless
  ALU E2M1 decode on `w2` (`cols = 4096`), cutting 29-layer MTP `guesses = 3` MoE decode time from
  `21.37 ms/sweep` to `17.47 ms/sweep` (`18.2%` faster).
- **Exact parity:** `nemochonk_gpu_batch4096_wmma_and_moe_decode_match_cpu_oracle` verifies all new and
  updated kernels against the CPU oracle (`< 5e-4` on BF16 WMMA and `w2`, `<= 1` BF16 ULP on `w1`,
  `< 1e-4` on decode MoE), and HIP mutants `588`, `589`, `595`, `596`, and `597` are all caught.

| Case (`--context 1048576`, `--guesses 3`) | Before (PR #218, `--prompt-batch 1024`) | After (`--prompt-batch 4096` + WMMA/MoE tuning) | Speedup |
|---|---|---|---|
| Short MTP decode (`guesses = 3`, 128 tok, server) | `30.67 tok/s` (`84.5 ms/sweep`) | **`31.2 tok/s`** (`79.0 ms/sweep`, `76/150` acc) | `1.07x` sweep |
| Cold 4K prefill (`4,019` tok, `0` cached, server) | - | **`2.98 s`** (**`1,348.7 tok/s`**) | - |
| Cold 8K prefill (`8,103` tok, `0` cached, exact `LONG_CTX_OK`) | `8.76 s` (`924.7 tok/s`) | **`6.36 s`** (**`1,274.1 tok/s`**) | **`1.38x`** |
| Cold 144K prefill (`144,058` tok, `0` cached, server) | `165.49 s` (`820.8 tok/s` at 136K) | **`129.77 s`** (**`1,110.1 tok/s`**) | **`1.35x`** |
| Decode at 144K context (`128` tok, `82/134` accepted) | `31.4 tok/s` (`94.8 ms/sweep` at 136K) | **`29.9 tok/s`** (`93.0 ms/sweep`) | `1.02x` sweep |
| Unified memory footprint (`1M` context loaded) | `73 GiB` (`47 GiB` free) | **`75 GiB`** (`45 GiB` free) | `+2 GiB` for 4x batch |

## NemoChonk-Nano-95B-A7B-Preview chunked WY GDP, zero-copy prep, and fused wide-residual passes on AMD Strix Halo (gfx1151), 2026-12-29 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, ROCm
`7.2.4`) serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `--context 1048576` (1M tokens),
`--guesses 3`, and default `--prompt-batch 4096` (target weights remain exact BF16 and MXFP4). Changes
over PR #219:

- **Zero-copy strided GDP conv1d+SiLU + L2-norm + decay/beta prep (`nemochonk_gdp_conv1d_prep_hm`, `82`
  VGPRs, `0` spill):** reads `q`, `k`, `v`, `decay`, and `beta` directly from `fused_out` into head-major
  BF16 (`q_hm`, `k_hm`, `v_hm`) and FP32 (`ld_hm`, `bt_hm`) while updating `q_conv`/`k_conv`/`v_conv` in
  one pass. Eliminates `deinterleave_6` on all 32 GDP layers, 3x `gdp_conv1d_silu_prefill`, and
  `gdp_prep_prefill`, and shrinks GDP scratch buffers by ~`435 MB` (`46 GiB` available at 1M context).
- **Single-kernel all-in-LDS WMMA Chunked WY GDP (`nemochonk_gdp_wy_all_in_one_c16`, `237` VGPRs, `0`
  spill):** runs `C = 16` tokens (`N = 48` Householder-3 steps) per chunk with all WY factors (`A`, `T`,
  `W`, `U`, `Attn`, `Vnew`, `Kdec`) inside 64 KB LDS (zero extra scratch DRAM), fusing strided
  `silu(gate)`, per-head `o_norm` RMSNorm, and optional direct BF16 output into `x_bf16`. Cuts 32-layer
  GDP prefill from ~`506 ms` to `232.7 ms` per 4K tokens (`2.17x`).
- **Fused wide-residual write + read + dual-read + direct BF16 cast (`nemochonk_wide_write_read_rmsnorm_batch`,
  `46` VGPRs, `0` spill):** fuses each sublayer's `wide_write` with the next block's entry `wide_read`
  (and `shortcut_in` dual-read for `GdpMoe`/`DsaMoe`) plus direct BF16 output in both batched prefill and
  HIP Graph decode/verify, eliminating ~`100` separate `streams` read passes and ~`72` `f32_to_bf16` calls.
- **Fused BF16 epilogues on `nemochonk_matmul_bf16_wmma_128` (`169` VGPRs, `0` spill) and
  `nemochonk_moe_reduce_rmsnorm_batch` (`19` VGPRs, `0` spill):** keeps `dense_mid`, `shared_mid`, and
  `routed_latent -> up_proj` in BF16 without intermediate `f32_to_bf16` passes.
- **Exact parity:** `nemochonk_gpu_gdp_wy_and_fused_wide_match_cpu_oracle` and the extended
  `nemochonk_gpu_batch4096_wmma_and_moe_decode_match_cpu_oracle` verify all new and updated kernels
  against the CPU oracle, and HIP mutants `573`, `588`, `589`, `590`, `595`, `596`, `597`, `598`, `599`,
  and `600` are all caught.

| Case (`--context 1048576`, `--guesses 3`, `--prompt-batch 4096`) | Before (PR #219) | After (WY GDP + fused wide-residual + BF16 epilogues) | Speedup |
|---|---|---|---|
| Short MTP decode (`guesses = 3`, 128 tok, server) | `31.2 tok/s` (`79.0 ms/sweep`) | **`30.5 tok/s`** (`80.2 ms/sweep`, `75/151` acc) | parity |
| Cold 4K prefill (`4,062` tok, `0` cached, server) | `2.98 s` (`1,348.7 tok/s` at 4,019 tok) | **`2.62 s`** (**`1,547.9 tok/s`**) | **`1.15x`** |
| Cold 8K prefill (`7,601` tok, `0` cached, exact `LONG_CTX_OK`) | `6.36 s` (`1,274.1 tok/s` at 8,103 tok) | **`5.21 s`** (**`1,460.2 tok/s`**) | **`1.15x`** |
| Cold 134K prefill (`133,676` tok, `0` cached, server) | `129.77 s` (`1,110.1 tok/s` at 144K) | **`106.16 s`** (**`1,259.2 tok/s`**) | **`1.13x`** |
| Decode at 134K context (`64` tok, `41/63` accepted) | `29.9 tok/s` (`93.0 ms/sweep` at 144K) | **`30.6 tok/s`** (`93.5 ms/sweep`) | parity |
| Unified memory footprint (`1M` context loaded) | `75 GiB` (`45 GiB` free) | **`75 GiB`** (`46 GiB` free) | ~`435 MB` saved |

## NemoChonk-Nano-95B-A7B-Preview HIP Graph verification, Q4_0 draft head, adaptive MTP, and n-gram suffix lookup on AMD Strix Halo (gfx1151), 2026-12-29 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, ROCm
`7.2.4`) serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `--context 1048576` (1M tokens), default
`--prompt-batch 4096`, and new default `--guesses 5` adaptive MTP plus up to 7-token prompt/output n-gram
suffix lookup (target weights remain 100% exact BF16 and MXFP4; all decoding is mathematically lossless).
Changes over PR #221:

- **HIP Graph `verify_batch` + GPU-side `verify_batch_argmax` and `step_argmax` (`NemoChonkEngine` +
  `HipNemoChonkOps`):** routes both greedy (`verify_batch_argmax`, 4-32 B D2H instead of 2.1-4.2 MB logit
  downloads + CPU scans) and sampled (`verify_batch`) server sweeps through per-batch-size cached HIP
  Graphs (`graph_verify[1..=8]`, `graph_verify_sparse[1..=8]`), eliminating host launch overhead and
  per-sweep re-captures across variable draft lengths.
- **Draft-only 4-bit `Q4_0` MTP `lm_head` (`nemochonk_quantize_bf16_to_q4`, `12` VGPRs, `0` spill;
  `nemochonk_matvec_q4`, `98` VGPRs, `0` spill):** cuts draft `lm_head` footprint from `428 MB` (`Q8_0`) to
  `226.5 MB` (saving ~`202 MB` unified memory) and cuts `lm_head` draft latency from `1.96 ms` to `0.95 ms`
  (`2.05x` faster than `Q8_0`, `3.54x` faster than BF16). Target verification still uses exact BF16
  `output.weight`.
- **Compile-time specialized single-weight-pass `B <= 8` BF16 matmul (`nemochonk_matmul_bf16_b8`, `146`
  VGPRs, `0` spill) + 7-slot strided GDP rollback:** streams each target BF16 weight row once for `B = 5..8`
  (`3.41 ms` at `B = 5`, `3.44 ms` at `B = 6`, `3.75 ms` at `B = 8` on `[131072, 3072]` = `214.7 GB/s`,
  95% of STREAM ceiling, vs `6.96 ms` for 2x `B = 4`) while generalizing GDP conv1d/recurrent rollback
  snapshots to `MAX_SPEC_GUESSES = 7` (~`100 MB` net memory saved overall after the `Q4_0` draft head).
- **Adaptive confidence-gated MTP drafting (`nemochonk_argmax_part_top2` + `nemochonk_argmax_reduce_top2`,
  `10`/`9` VGPRs, `0` spill) + zero-cost prompt/output n-gram suffix lookup (`ngram_suffix_draft`):**
  computes exact `top1 - top2` logit margin in the draft argmax pass to stop early on uncertain tokens
  and push up to 5 drafts on confident syntax; tries longest-match recent n-gram suffix lookup (`n = 6..3`,
  up to 7 drafts, `< 0.03 ms` CPU) before MTP so code edits and verbatim quotes skip MTP drafting entirely.
- **Exact parity:** `nemochonk_gpu_spec_decode_q4_b8_top2_match_cpu_oracle` and
  `ngram_suffix_draft_prefers_longest_and_most_recent_match` verify every new kernel and engine path
  against the CPU oracle, and mutants `574`, `582`, `601`, `602`, `603`, and `604` are all caught.

| Case (`--context 1048576`, `--prompt-batch 4096`) | Before (PR #221, fixed `--guesses 3`) | After (HIP Graph verify + Q4 draft + adaptive MTP + n-gram) | Speedup |
|---|---|---|---|
| Short Rust coding (`128` tok, `temp = 0`) | `30.5 tok/s` (`80.2 ms/sw`) | **`33.6 tok/s`** (**`72.7 ms/sw`**, `2.44 tok/sw`) | **`1.10x`** |
| Rust coding (`256` tok, `temp = 0`) | ~`30.5 tok/s` | **`37.1 tok/s`** (**`75.5 ms/sw`**, `2.80 tok/sw`) | **`1.22x`** |
| Code edit / refactor (`400` tok, `temp = 0`, n-gram + `B <= 8`) | ~`30.5 tok/s` | **`55.2 tok/s`** (**`76.1 ms/sw`**, `4.20 tok/sw`, `304/424` acc) | **`1.81x`** |
| Sampled decode (`160` tok, `temp = 0.7`, HIP Graph `verify_batch`) | ~`22 tok/s` | **`28.1 tok/s`** (**`71.6 ms/sw`**, `2.01 tok/sw`) | **`~1.28x`** |
| Cold 8K needle (`7,601` tok, exact `LONG_CTX_OK`) | `5.21 s`, `30.0 tok/s` (`90.6 ms/sw`) | `5.32 s` (`1,428.3 tok/s`), **`31.5 tok/s`** (**`80.6 ms/sw`**) | **`1.12x` sweep** |
| Unified memory footprint (`1M` context loaded) | `75 GiB` (`46 GiB` free) | **`74 GiB`** (`46 GiB` free) | ~`100 MB` net saved |

## NemoChonk-Nano-95B-A7B-Preview host prefix snapshot cache and served-turn replay on AMD Strix Halo (gfx1151), 2026-12-29 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, ROCm
`7.2.4`) serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `--context 1048576`, `--prompt-batch 4096`,
adaptive `--guesses 5` (+7 n-gram suffix), and default `--cache-mb 2048` (`2048 MiB` host LRU prefix cache;
target weights remain 100% exact BF16 and MXFP4). Changes over PR #222:

- **Lossless packed-FP8 `NemoChonkSnapshot` + `restore` (`NemoChonkOps`, `CpuNemoChonkOps`,
  `HipNemoChonkOps`):** snapshots all 32 GDP conv1d/recurrent states (`66.3 MiB` fixed), all 12 main DSA
  layers + 1 MTP DSA layer in raw packed FP8-E4M3 + UE8M0 scales up to `pos` (`8.38 KiB/token`: ~`133 MiB`
  at 8K tokens, ~`334 MiB` at 32K tokens, ~`1.16 GiB` at 134K tokens), and `last_target_hidden` + `mtp_pos`
  with zero quantization drift and no unused-tail allocation.
- **Bounded LRU `PrefixCache` + pre-eviction & `trim_host_heap()` (`NemoChonkEngine`):** respects
  `--cache-mb`, pre-evicts oldest entries and trims glibc heap before allocating new snapshots, removes a
  target cache-hit entry before flushing live state under tight budgets, and preserves partial prefills on
  client cancellation both in-place (`--cache-mb 0`) and across intervening requests (`--cache-mb > 0`).
- **Served-turn replay across stripped reasoning and reformatted tool JSON (`NemoChonkServed` +
  `encode_chat_more_turns_after_multimodal` + `tool_calls_equivalent`):** OpenAI-compatible clients strip
  `reasoning_content` (`[THINK]...[/THINK]`) or reformat tool-call JSON whitespace on follow-up turns,
  previously forcing `0` reused tokens on every multi-turn tool call. `NemoChonkEngine` now matches served
  turns in live state and `PrefixCache`, retains the exact prior token stream (including `[THINK]` blocks
  and image spans), and encodes only new trailing messages.
- **Tests and mutants:** added `incremental_more_turns_matches_full_encode`,
  `nemochonk_engine_prefix_cache_survives_session_switch_evicts_lru_and_preserves_cancel`,
  `nemochonk_engine_served_turn_reuses_prefix_when_client_strips_reasoning_or_reformats_tools`, and GPU
  parity test `nemochonk_gpu_snapshot_restore_matches_cpu_and_survives_longer_pollution` (`28/28`
  `dluth-hip` tests passing). Refreshed mutants `578` and `587` and added mutants `605`, `606`, `607`
  (CPU), and `608` (HIP), all verified killed.

| Case (`--context 1048576`, `--cache-mb 2048`, stripped reasoning on follow-up) | Cold prefill (before PR 4) | Warm restore after intervening side request (PR 4) | Speedup |
|---|---|---|---|
| 8K multi-turn (`8,453` tok, `8,438` held = `99.8%`, exact `ZEBRA-9472`) | `5.72 s` prompt (`5.86 s` TTFT) | **`0.13 s` prompt** (**`0.25 s` TTFT**, `33.1 tok/s`) | **`44x` prompt** (`23x` TTFT) |
| 32K multi-turn (`33,285` tok, `33,271` held = `99.96%`, exact `ORCHID-5183`) | `24.07 s` prompt (`24.25 s` TTFT) | **`0.13 s` prompt** (**`0.26 s` TTFT**, `34.3 tok/s`) | **`185x` prompt** (`93x` TTFT) |
| Switch back 32K -> 8K Turn 3 (`8,508` tok, `8,497` held = `99.9%`) | `5.72 s` prompt | **`0.11 s` prompt** (**`0.26 s` TTFT**, `38.3 tok/s`) | **`52x` prompt** |
| Sparse FP8 2.7K multi-turn (`2,738` tok, `2,716` held, exact `FALCON-8841`) | `1.77 s` prompt (`1.94 s` TTFT) | **`0.15 s` prompt** (**`0.24 s` TTFT**, `31.6 tok/s`) | **`12x` prompt** (`8x` TTFT) |
| Host RSS holding 8K + 32K + side snapshots (`1M` context loaded) | `74 GiB` used (`46 GiB` free) | **`75 GiB` used (`45 GiB` free)** (`726 MiB` `RssAnon`) | bounded by `--cache-mb` |

## NemoChonk-Nano-95B-A7B-Preview opt-in Q8_0 target linear quantization on AMD Strix Halo (gfx1151), 2026-12-29 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, ROCm
`7.2.4`) serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `--context 1048576`, `--prompt-batch 4096`,
adaptive `--guesses 5` (+7 n-gram suffix), default `--cache-mb 2048`, and opt-in `--linear-quant q8`
(default remains lossless `--linear-quant bf16`). Changes over PR #223:

- **On-load block-32 `Q8_0` quantization for eligible (`cols % 32 == 0`) BF16 target linear projections
  (`DevLinear::Q8`, `HipNemoChonkOps::load_with_quant`, `dluth-hip serve`/`generate --linear-quant q8`):**
  quantizes the `8.54 GB` of active BF16 projections (GDP, DSA, dense FFN, MoE shared/gate/down/up, MTP, and
  `output.weight` `lm_head`, after deriving the draft-only `Q4_0` `lm_head` from the original BF16 tensor) on
  the GPU during load (`nemochonk_quantize_bf16_to_q8`, `11` VGPRs, `0` spill) into `int8` codes + FP32
  block-32 scales (`9.0 bpw`, `4.81 GB`), freeing the temporary BF16 upload buffer immediately after each
  tensor (`~3.7 GB` weight reduction; `71 GiB` used / `49 GiB` available at 1M context vs `74 GiB` BF16).
  The checkpoint's `params.json` confirms these projections were trained with `1x32` block FP8-E4M3 (3-bit
  mantissa), so symmetric block-32 `Q8_0` (7-bit mantissa) preserves near-BF16 accuracy.
- **Coalesced 2x-prefetched Q8_0 decode kernels (`nemochonk_matvec_q8`, `73` VGPRs, `0` spill;
  `nemochonk_matmul_q8_b8`, `175` VGPRs, `0` spill):** `nemochonk_matvec_q8` uses 2x-prefetched contiguous
  `uint4` loads (`3.97 ms` = `228.1 GB/s` on `[262144, 3072]` `B = 1` vs `6.71 ms` BF16, `1.69x`), and
  compile-time specialized `nemochonk_matmul_q8_b8` (`B <= 8`) uses 2x-prefetched contiguous `uint2` loads
  matching `matmul_bf16_b8`'s 8-element step and 32B activation coalescing (`4.46 ms` = `203.1 GB/s` on
  `[262144, 3072]` `B = 6` vs `6.84 ms` BF16, `1.53x`).
- **L2-swizzled RDNA 3.5 Q8_0->BF16 WMMA prefill (`nemochonk_matmul_q8_wmma_128`, `174` VGPRs, `0` spill):**
  `BM = 128, BN = 128, BK = 64` 4x2 wave grid with `v_perm_b32` symmetric BF16 packing ahead of
  `__syncthreads()`, fused `out_is_bf16` and `clamped_relu2` epilogues, sustaining `38.5 TFLOPS` (`6.73 ms`
  on `[10304, 3072]` `B = 4096` vs `6.17 ms` / `42.0 TFLOPS` BF16).
- **CPU oracle, parity tests, and mutants:** added `quantize_bf16_to_q8` and `matvec_q8` in `dluth-kernels`
  (`q8_quantize_and_matvec_agree_with_dequantized_reference`), CLI parsing tests in `dluth-serve` (CPU
  `dluth serve` cleanly refuses `--linear-quant`), and `nemochonk_gpu_q8_linears_match_cpu_oracle` in
  `dluth-hip` (`29/29` `dluth-hip` tests passing). Added mutants `609` (CPU), `610` (HIP), and `611` (HIP),
  all verified killed.

| Case (`--context 1048576`, `--prompt-batch 4096`, `--guesses 5`) | BF16 (`--linear-quant bf16`) | Q8_0 (`--linear-quant q8`) | Speedup / Notes |
|---|---|---|---|
| SPSC-128 exact-prompt parity (`39` tok, `128` gen, `temp = 0`) | `28.5 tok/s` (`68.1 ms/sw`, `62/165` acc) | **`39.8 tok/s`** (**`50.3 ms/sw`**, `64/164` acc) | **`1.40x`** (`1.35x` sweep; `241/540` exact prefix chars) |
| Rust coding (`128` to `256` tok, `temp = 0`) | `33.6` to `37.1 tok/s` (`72.7` to `75.5 ms/sw`) | **`37.1` to `39.1 tok/s`** (**`51.4` to `53.3 ms/sw`**) | **`1.37x` to `1.47x` sweep** |
| Code edit / refactor (`400` tok, `temp = 0`, n-gram + `B <= 8`) | `55.2 tok/s` (`76.1 ms/sw`, `4.20 tok/sw`) | **`70.3 tok/s`** (**`65.4 ms/sw`**, `4.60 tok/sw`, `313/446` acc) | **`1.27x`** |
| Sampled decode (`160` tok, `temp = 0.7`, HIP Graph `verify_batch`) | `28.1 tok/s` (`71.6 ms/sw`) | **`33.7 tok/s`** (**`52.2 ms/sw`**) | **`1.20x`** (`1.37x` sweep) |
| Cold 4K prefill (`3,823` tok, `0` cached) | `1,547.9 tok/s` (`4,062` tok) | **`1,427.4 tok/s`** (`2.68 s`) | `0.92x` |
| Cold 8K diverse needle (`7,890` to `8,350` tok, exact `LONG_CTX_OK`) | `1,428.3 tok/s`, `31.5 tok/s` (`80.6 ms/sw`) | **`1,354` to `1,358 tok/s`**, **`38.0` to `41.1 tok/s`** (**`56.7` to `63.7 ms/sw`**) | **`1.21x` to `1.30x` decode**, exact recall |
| Unified memory footprint (`1M` context loaded) | `74 GiB` used (`46 GiB` free) | **`71 GiB` used (`49 GiB` available)** | **`~3.7 GB` weights saved** |

## NemoChonk-Nano-95B-A7B-Preview WMMA FlashMQA and zero-byte row-K rotation on AMD Strix Halo (gfx1151), 2026-12-29 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, ROCm
`7.2.4`) serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `--context 1048576`, `--prompt-batch 4096`,
adaptive `--guesses 5` (+7 n-gram suffix), and default `--cache-mb 2048` in both default lossless
`--linear-quant bf16` (`74 GiB` used) and opt-in `--linear-quant q8` (`71 GiB` used). Both optimizations
are mathematically exact and use zero extra device memory. Changes over PR #224:

- **RDNA 3.5 BF16 WMMA shared-KV FlashMQA (`nemochonk_dsa_mqa_shared_fp8_wmma`, `164` VGPRs, `0` spill,
  `32,576 B` LDS):** replaces the scalar FP32 shared-KV MQA kernel on causal and sparse DSA prefill. Four
  wave32 threads (`128` threads/WG) share one `[32, 256]` FP8-E4M3 K/V tile across all 16 query heads,
  prefetch V into registers ahead of the `Q @ K^T` WMMA loop, unpack FP8-E4M3 * UE8M0 bit-exactly to BF16
  via `v_perm_b32`, and run exact FP32 online softmax (`max_diff = 1.33e-5`, `cos = 0.99999993` vs FP32
  oracle), cutting 8-layer DSA MQA from `492.9 ms` to `148.8 ms` (`3.31x`) at 4K and `672.8 ms` to `210.2 ms`
  (`3.20x`) per 4K chunk at long context.
- **Zero-byte per-row circular K-tile rotation (`nemochonk_rotate_rows_in_place`, `nemochonk_f32_to_bf16_rot`,
  `DevLinear.k_rotated`, `DevExperts::Mxfp4.w2_k_rotated`):** on `gfx1151`, row strides that are multiples
  of `4,096` columns (`MoE w2 [768, 4096]`, `Shared w2 [3072, 4096]`, `Dense w2 [3072, 12288]`, and
  `DSA wo [3072, 4096]`) camp on the same L2/memory-channel banks across rows. Rotating each weight row `r`
  in place during load by `(r & 31) * 64` columns (a multiple of 2 Q8_0/MXFP4 blocks, `0` extra VRAM) and
  emitting matching rotated BF16 intermediates (`out_is_bf16 = 2`) from `w1` into `w2` (or via
  `f32_to_bf16_rot` for `DSA wo`) lifts 36-layer MXFP4 `MoE w2` prefill from `539.0 ms` to `324.2 ms`
  (`1.66x`) and `Shared/Dense w2` + `DSA wo` by `1.49x` to `2.01x` (`~47 TFLOPS` BF16 / `~42 TFLOPS` Q8).
  Decode kernels (`matvec_bf16`, `matmul_bf16`, `matmul_bf16_b8`, `matvec_q8`, `matmul_q8_b8`,
  `moe_mxfp4_matvec*`, `moe_mxfp4_grouped`) keep 100% contiguous weight reads and un-rotate the small
  activation vector (with a wave-uniform `rot_v == 0` fast loop in `matmul_q8_b8` preserving `198.3 GB/s`
  and `0` spill across all 17 modified/new kernels).
- **Parity tests and mutants:** added `nemochonk_gpu_wmma_mqa_and_row_k_rotation_match_cpu_oracle` covering
  causal and sparse WMMA FlashMQA, rotated BF16 and Q8 decode/WMMA/chained FFN, and rotated MXFP4 MoE across
  all 6 MoE kernels (`30/30` `dluth-hip` tests passing). Refreshed HIP mutants `575` and `611` and added HIP
  mutants `612` and `613`, all verified killed on `gfx1151`.

| Case (`--context 1048576`, `--prompt-batch 4096`, `--guesses 5`, `0` cached) | BF16 (`--linear-quant bf16`, `74 GiB`) | Q8_0 (`--linear-quant q8`, `71 GiB`) | Notes |
|---|---|---|---|
| Cold 4K prefill (`4,094` tok) | **`1,860.9 tok/s`** (`2.20 s` prompt, `1,741.5` HTTP TTFT) | **`1,835.9 tok/s`** (`2.23 s` prompt, `1,745.1` HTTP TTFT) | `+20.2%` BF16 / `+28.6%` Q8 vs PR #224 |
| Cold 8K needle (`8,146` tok, exact `LONG_CTX_OK`) | **`1,814.3 tok/s`** (`4.49 s`), `33.6 tok/s` decode | **`1,778.6 tok/s`** (`4.58 s`), **`39.1 tok/s`** (`60.0 ms/sw`) | `+24.2%` BF16 / `+31.4%` Q8 prefill |
| Cold 16K needle (`14,806` tok, exact `LONG_CTX_OK`) | **`1,721.6 tok/s`** (`8.60 s`), `36.4 tok/s` decode | n/a | exact recall |
| Cold 32K needle (`32,626` tok, exact `LONG_CTX_OK`) | **`1,705.5 tok/s`** (`19.13 s`), `35.6 tok/s` decode | **`1,668.0 tok/s`** (`19.56 s`), **`40.0 tok/s`** (`60.0 ms/sw`) | exact recall |
| Cold 64K needle (`65,206` tok, exact `LONG_CTX_OK`) | **`1,656.2 tok/s`** (`39.37 s`), `34.1 tok/s` decode | **`1,617.2 tok/s`** (`40.32 s`), **`43.0 tok/s`** (`59.6 ms/sw`) | `89%` / `88%` prefill retention at 64K |
| Rust coding greedy (`200` tok, `temp = 0`) | `38.6 tok/s` (`73.9 ms/sw`) | **`41.4 tok/s`** (`55.5 ms/sw`) | zero extra VRAM |
| Rust coding sampled (`200` tok, `temp = 0.7`) | n/a | **`46.2 tok/s`** (`58.5 ms/sw`) | HIP Graph `verify_batch` |

## NemoChonk-Nano-95B-A7B-Preview parallel GDP WY split and wide MXFP4 MoE on AMD Strix Halo (gfx1151), 2026-12-29 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, ROCm
`7.2.4`) serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `--context 1048576`, `--prompt-batch 4096`,
adaptive `--guesses 5` (+7 n-gram suffix), and default `--cache-mb 2048` in both default lossless
`--linear-quant bf16` (`74 GiB` used) and opt-in `--linear-quant q8` (`71 GiB` used). All three kernel
changes are mathematically lossless and use zero extra device memory. Changes over PR #225:

- **Fused conv1d + parallel Phase-1 / slim Phase-2 chunked WY GDP (`nemochonk_gdp_prep_wy_p1_c16`, `82`
  VGPRs, `0` spill, `38,912 B` LDS; `nemochonk_gdp_wy_p2_c16`, `160` VGPRs, `0` spill, `47,168 B` LDS):**
  moves `K@K^T`, `Q@K^T`, `48x48` lower-triangular inversion, `U_0`, `W`, and `K_d` out of the 24-workgroup
  serial chunk loop into a 6,144-workgroup `(heads_v = 24, num_chunks = 256)` parallel kernel fused with
  conv1d+SiLU+L2norm+decay/beta, reusing the idle `scratch.exp_mid` buffer (`320 MiB`) for temporary `W`
  (`72 MiB`) and `at` (`9 MiB`) with zero extra VRAM (`231.4 ms` -> `219.0 ms` across 32 layers in
  isolation, falling back to `gdp_conv1d_prep_hm` + `gdp_wy_all_in_one_c16` on small configs).
- **512-thread `BM=128, BN=256, BK=64` MXFP4 MoE prefill WMMA (`nemochonk_moe_mxfp4_grouped_wmma_m128_n256`,
  `148` VGPRs, `0` spill, `55,808 B` LDS):** doubles N-tile activation reuse of `sh_a`, halves `exp_mid`
  reads on `w2`, uses zero-VMEM `v_perm_b32` E2M1 dequantization (`e2m1_x2_to_f32`), early-exits `x <= 0`
  in `clamped_relu2_f32`, and supports rotated `w1 (out_is_bf16 = 2) -> w2 (x_is_per_slot = 7)` (`414.2 ->
  339.3 ms` on `w1` and `386.5 -> 341.7 ms` on `w2` on skewed 512-expert `B = 4096` routing).
- **Low-VGPR `count == 1` + `v_perm_b32` + staggered-weight decode MXFP4 MoE (`nemochonk_moe_mxfp4_grouped`
  and `nemochonk_moe_mxfp4_grouped_8l`, both `127` VGPRs, `0` spill):** cuts VGPR usage from `227` to `127`,
  adds a 2x-`uint4` prefetched `count == 1` fast path for single-slot experts (~89% of active experts on
  512-expert `B = 6` decode), switches to `v_perm_b32` E2M1 dequantization, and keeps activation reads
  contiguous while staggering rotated weight block indices (`33.12 -> 30.14 ms` across 50 active experts).
- **Parity tests and mutants:** added `nemochonk_gpu_gdp_wy_split_and_moe_n256_match_cpu_oracle` (`31/31`
  `dluth-hip` tests passing), refreshed HIP mutant `597`, and added HIP mutants `614` and `615` (all 3
  verified killed on `gfx1151`).

| Case (`--context 1048576`, `--prompt-batch 4096`, `--guesses 5`, `0` cached) | BF16 (`--linear-quant bf16`, `74 GiB`) | Q8_0 (`--linear-quant q8`, `71 GiB`) | Notes |
|---|---|---|---|
| Cold 4K prefill (`4,066` tok) | **`1,900.0 tok/s`** (`2.14 s` prompt, `1,787.9` HTTP TTFT) | **`1,873.7 tok/s`** (`2.17 s` prompt, `1,770.8` HTTP TTFT) | `+39.1` BF16 / `+37.8` Q8 vs PR #225 |
| Cold 8K needle (`8,146` tok, exact `LONG_CTX_OK`) | **`1,810.2 tok/s`** (`4.50 s`), **`38.2 tok/s`** decode (8.7K) | **`1,763.2 tok/s`** (`4.62 s`), **`44.4 tok/s`** decode (8.7K) | `+14%` decode vs PR #225 |
| Cold 32K (`34,700` tok) | **`1,736.7 tok/s`** (`19.98 s`), **`40.4 tok/s`** decode | **`1,702.6 tok/s`** (`20.38 s`), **`46.2 tok/s`** decode | `+31` to `+35 tok/s` prefill, `+15%` decode |
| Cold 64K (`69,312` tok) | **`1,685.6 tok/s`** (`41.12 s`), **`38.7 tok/s`** decode | **`1,644.0 tok/s`** (`42.16 s`), **`49.6 tok/s`** decode | `89%` / `88%` retention, `+15%` decode |
| Rust coding greedy (`200` tok, `temp = 0`) | `30.8 tok/s` (`69.0 ms/sw`) | **`39.1 tok/s`** (`53.3 ms/sw`) | `-4.9 ms/sw` BF16 / `-2.2 ms/sw` Q8 sweep |
| Rust coding sampled (`200` tok, `temp = 0.6`) | `29.7 tok/s` (`70.1 ms/sw`) | **`36.9 tok/s`** (`55.3 ms/sw`) | HIP Graph `verify_batch` |

## NemoChonk-Nano-95B-A7B-Preview unified FP32/FP8 FlashMQA, wide target WMMA, zero-deinterleave GDP, and 15-token suffix verification on AMD Strix Halo (gfx1151), 2026-12-29 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, ROCm
`7.2.4`) serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `--context 1048576`, `--prompt-batch 4096`,
adaptive `--guesses 5` (+15 n-gram suffix), and default `--cache-mb 2048` in both default lossless
`--linear-quant bf16` (`74 GiB` used) and opt-in `--linear-quant q8` (`71 GiB` used). All five changes are
mathematically lossless and compile with zero VGPR/SGPR spills:

- **Unified 4-barrier FP8 + FP32 WMMA FlashMQA (`nemochonk_dsa_mqa_shared_fp8_wmma`, `209` VGPRs, `0` spill)
  and hoisted `idx_q` BF16 cast:** folds the MTP layer's FP32 KV cache (`k_sc == nullptr`) directly into the
  4-wave BF16 WMMA FlashMQA kernel (eliminating the scalar FP32 `dsa_mqa_prefill` + `dsa_mqa_selected_batch`
  fallback), drops per-tile barriers from 6 to 4 by overlapping V transpose with `sh_s` accumulation, and casts
  `dsa_idx_q` to BF16 once per layer instead of once per 64-token sub-batch (`206.3 ms` -> `159.5 ms` across
  all 9 DSA layers at 4K).
- **Fixed `pos_ptr != nullptr` indexer scoring for `batch > 4` (`nemochonk_dsa_indexer_scores_wmma`, `102`
  VGPRs, `0` spill):** launches `(160, batch.div_ceil(8), 1)` with `blockDim.x == 128` and scores up to 8
  tokens (`32` rows) per Y-block, fixing a latent bug where slots `4..7` were unscored above `seq > 2048` and
  enabling arbitrary verification batches up to 16 tokens (`MAX_SPEC_GUESSES = 15`).
- **512-thread `BM=128, BN=256, BK=64` wide target linears (`nemochonk_matmul_bf16_wmma_256`, `166` VGPRs;
  `nemochonk_matmul_q8_wmma_256`, `171` VGPRs, `0` spill) + templated BF16-fused GDP parallel WY
  (`nemochonk_gdp_prep_wy_p1_c16_bf16`, `78` VGPRs, `0` spill):** halves GDP `fused_out` traffic (`303.6 MB`
  -> `151.8 MB` across 32 layers) while dropping `p1` VGPRs from `82` to `78`, cutting 4K `gdp_prep_wy_p1_c16`
  from `153.3 ms` to `137.5 ms` (`-15.8 ms`) and pushing the 4,046-token BF16 kernel profile past `2,000 tok/s`
  (`2,073.2 ms` -> `2,004.5 ms`, `2,018.5 tok/s`).
- **Zero-deinterleave decode GDP (`nemochonk_gdp_conv1d_silu_fused_batch`, `39` VGPRs, `0` spill +
  `gdb_stride` on `nemochonk_gdp_recurrent_norm_batch`):** eliminates `deinterleave_6` (`32` calls/sweep) and
  2 of 3 conv1d launches per GDP layer (`96` fewer kernel launches per decode sweep, `6,045` -> `5,277` calls
  over 8 sweeps).
- **Single-download adaptive MTP drafting and 15-token lossless n-gram suffix verification
  (`MAX_SPEC_GUESSES = 15`):** packs `(next_tok, margin)` contiguously in `draft_toks` (1 host download per
  draft step instead of 2) and widens lossless n-gram suffix verification from 7 to 15 tokens per sweep,
  lifting code-edit/refactor throughput from `55.2` to `78.2 tok/s` (BF16) and `70.3` to `84.5 tok/s` (Q8_0).
- **Parity tests and mutants:** added
  `nemochonk_gpu_pr8_fp32_mqa_wmma256_fused_gdp_and_b16_indexer_match_cpu_oracle` (`32/32` `dluth-hip` tests
  passing) and HIP mutants `616`, `617`, and `618`, all verified killed on `gfx1151`.

| Case (`--context 1048576`, `--prompt-batch 4096`, `--guesses 5`, `0` cached) | BF16 (`--linear-quant bf16`, `74 GiB`) | Q8_0 (`--linear-quant q8`, `71 GiB`) | Notes |
|---|---|---|---|
| 4K kernel profile (`4,046` tok, cold) | **`2,018.5 tok/s`** (`2,004.5 ms`) | n/a | crosses `2,000 tok/s` (`-68.7 ms` vs PR #226) |
| Cold 8K HTTP TTFT (`8,086` tok) | n/a | **`1,808.5 tok/s`** (`4.47 s`) | `+45.3 tok/s` vs PR #226 |
| Cold 10.4K needle (`10,449` tok, exact `LONG_CTX_OK`) | **`1,772.1 tok/s`** (`5.90 s`), `42.4 tok/s` decode | **`1,719.6 tok/s`** (`6.08 s`), **`44.8 tok/s`** decode | exact recall |
| Cold 42.4K needle (`42,429` tok, exact `LONG_CTX_OK`) | **`1,745.5 tok/s`** (`24.31 s`), `33.4 tok/s` decode | **`1,697.9 tok/s`** (`24.99 s`), **`39.6 tok/s`** decode | exact recall |
| Cold 85.1K needle (`85,069` tok, exact `LONG_CTX_OK`) | **`1,676.1 tok/s`** (`50.75 s`), `36.2 tok/s` decode | **`1,625.6 tok/s`** (`52.33 s`), **`45.5 tok/s`** decode | exact recall at 85K |
| Rust coding greedy (`256` tok, `temp = 0`) | `29.3 tok/s` | **`39.7 tok/s`** | exact lossless decode |
| Rust coding sampled (`256` tok, `temp = 0.7`) | `28.9 tok/s` | **`37.5 tok/s`** | HIP Graph `verify_batch` |
| Code edit/refactor (`320` tok, `temp = 0`, 15-tok suffix) | **`78.2 tok/s`** | **`84.5 tok/s`** | `+41.7%` BF16 / `+20.2%` Q8 vs PR #226 |

## NemoChonk-Nano-95B-A7B-Preview hardware `v_dot2_f32_bf16` verify GEMMs, zero-deinterleave MoE, and GPU near-best candidate filtering on AMD Strix Halo (gfx1151), 2026-12-29 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, ROCm
`7.2.4`) serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` at `--context 1048576`, `--prompt-batch 4096`,
adaptive `--guesses 5` (+15 n-gram suffix), and default `--cache-mb 2048` in both default lossless
`--linear-quant bf16` (`74 GiB` used) and opt-in `--linear-quant q8` (`71 GiB` used). All three changes are
lossless and compile with zero VGPR/SGPR spills:

- **Single-pass hardware `v_dot2_f32_bf16` decode and verify GEMMs (`nemochonk_matmul_q8_dot2_b8/b12/b16`,
  `63`/`83`/`103` VGPRs; `nemochonk_matmul_bf16_dot2_b12/b16`, `81`/`101` VGPRs, `0` spill) and `B = 17`
  WMMA threshold:** replaces two-pass `b8` splits and 7/8-empty `BM=128` WMMA tiles across `B = 5..16` with
  single-pass `v_dot2_f32_bf16` kernels (`amdgpu_waves_per_eu(2, 8)` on `b16` avoids the 96-VGPR register-pressure
  serialization cliff, sustaining `189 GB/s` on 134 MB BF16 at `B = 16`). Also routes BF16 `B = 2..4` through
  `nemochonk_matmul_bf16_b8`.
- **Zero-deinterleave MoE routing and input conversion (`src_stride` on `nemochonk_sigmoid_score_bias_route_batch`,
  `x_stride` on `moe_mxfp4_grouped_impl`, and `nemochonk_f32_to_bf16_strided`, `14` VGPRs, `0` spill):** eliminates
  all 29 `deinterleave_6` calls per sweep in both decode and prefill whenever `num_experts % 4 == 0 &&
  expert_latent_dim % 8 == 0`, pushing cold live 4K server prompt speed past `2,000 tok/s` (`2,006.4 tok/s`
  BF16, `2,020.1 tok/s` in the 4K kernel profile) and cutting 8-sweep MTP profile time from `631.9` to `618.0 ms`.
- **Bit-exact GPU near-best candidate filter for sampled `verify_batch` (`nemochonk_filter_near_logits`, `9` VGPRs,
  `0` spill + `NemoChonkOps::verify_batch_near` + `Sampler::near_reach_delta`):** replaces `6.3` to `16.8 MB`
  full-vocab logit downloads on sampled speculative verification (`temperature > 0`, `presence_penalty == 0`) with
  a `< 2 KB` candidate download fed into `Sampler::pick_from_top`, matching `Sampler::pick` bit-for-bit and lifting
  sampled code edits to `80.8 tok/s` BF16 (`81.8 ms/sw`) and `80.3 tok/s` Q8 (`69.3 ms/sw`).
- **Parity tests and mutants:** added `nemochonk_gpu_pr9_dot2_strided_moe_and_near_logits_match_cpu_oracle`
  (`33/33` `dluth-hip` tests passing), `near_reach_delta_unordered_candidates_match_full_pick_bit_for_bit`,
  HIP mutants `619`, `620`, and `621`, and CPU mutant `622`, all verified killed.

| Case (`--context 1048576`, `--prompt-batch 4096`, `--guesses 5`, `0` cached) | BF16 (`--linear-quant bf16`, `74 GiB`) | Q8_0 (`--linear-quant q8`, `71 GiB`) | Notes |
|---|---|---|---|
| 4K kernel profile (`4,046` tok, cold) | **`2,020.1 tok/s`** (`2,002.9 ms`) | n/a | `0` MoE `deinterleave_6` calls |
| Cold 4K needle (`4,053` tok, exact `LONG_CTX_OK`) | **`2,006.4 tok/s`** server (`1,890.0` HTTP TTFT, `2.02 s` prompt) | **`1,958.0 tok/s`** server (`1,861.5` HTTP TTFT, `2.07 s` prompt) | crosses `2,000 tok/s` live server prefill |
| Cold 8K needle (`8,265` tok, exact `LONG_CTX_OK`) | **`1,778.2 tok/s`** (`4.65 s`), **`41.2 tok/s`** decode | **`1,736.8 tok/s`** (`4.76 s`), **`42.0 tok/s`** decode | exact recall |
| Cold 32K needle (`32,913` tok, exact `LONG_CTX_OK`) | **`1,761.9 tok/s`** (`18.68 s`), `34.7 tok/s` decode | **`1,708.5 tok/s`** (`19.26 s`), **`41.4 tok/s`** decode | exact recall |
| Cold 64K needle (`65,829` tok, exact `LONG_CTX_OK`) | **`1,712.0 tok/s`** (`38.45 s`), `36.7 tok/s` decode | **`1,660.3 tok/s`** (`39.65 s`), **`46.4 tok/s`** decode | crosses `1,700 tok/s` at 64K |
| Rust coding greedy (`256` tok, `temp = 0`) | **`34.3 tok/s`** (`70.3 ms/sw`) | **`43.7 tok/s`** (`54.3 ms/sw`) | `+17.1%` BF16 / `+10.1%` Q8 vs PR #227 |
| Rust coding sampled (`256` tok, `temp = 0.7`) | **`30.1 tok/s`** (`69.0 ms/sw`) | **`38.4 tok/s`** (`52.1 ms/sw`) | bit-exact `filter_near_logits` |
| Code edit/refactor greedy (`320` tok, `temp = 0`) | **`83.2 tok/s`** (`81.3 ms/sw`) | **`95.1 tok/s`** (`69.4 ms/sw`) | `+6.4%` BF16 / `+12.5%` Q8 vs PR #227 |
| Code edit/refactor sampled (`320` tok, `temp = 0.7`) | **`80.8 tok/s`** (`81.8 ms/sw`) | **`80.3 tok/s`** (`69.3 ms/sw`) | bit-exact `filter_near_logits` + `dot2_b16` |

## NemoChonk-Nano-95B-A7B-Preview Q8-calibrated adaptive MTP confidence gating on AMD Strix Halo (gfx1151), 2026-12-29 (UTC)

Measured on the same AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X, ROCm
`7.2.4`) serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` with `--linear-quant q8`, `--context 1048576`,
`--prompt-batch 4096`, and `--guesses 5` (+15 n-gram suffix). Because block-32 `Q8_0` target linears roughly
halve the fixed target sweep cost while each extra draft token still activates ~9.5 distinct routed MXFP4
experts (`~920 MB` across 29 MoE layers, `+4.3 ms` verify plus `+2.4 ms` draft), tightening the Q8 adaptive
MTP top1-minus-top2 logit margin ladder from `(0.6, 1.0, 1.8)` to `(1.8, 2.5, 3.2, 3.8)` (keeping BF16 at
`(0.6, 1.0, 1.8)`) improves all four decode workloads losslessly (`+6.0%` four-workload average):

| Case (`256` tok, `--linear-quant q8`) | Before (`0.6 / 1.0 / 1.8`) | After (`1.8 / 2.5 / 3.2 / 3.8`) | Delta |
|---|---|---|---|
| Rust coding greedy (`temp = 0`) | `44.4 tok/s` (`53.3 ms/sw`) | **`46.3 tok/s`** (`47.2 ms/sw`) | `+4.3%` (`-6.1 ms/sw`) |
| Rust coding sampled (`temp = 0.7`) | `40.8 tok/s` (`51.0 ms/sw`) | **`42.9 tok/s`** (`45.5 ms/sw`) | `+5.1%` (`-5.5 ms/sw`) |
| Technical prose greedy (`temp = 0`) | `36.7 tok/s` | **`37.2 tok/s`** | `+1.4%` |
| Math proof greedy (`temp = 0`) | `38.1 tok/s` | **`43.3 tok/s`** | **`+13.6%`** |
| 4-workload average | `40.0 tok/s` | **`42.4 tok/s`** | **`+6.0%`** |

## The target for the first release

On a GB10, measured this way, Dlúth serving Inkling 2 Mini is to match or beat the baseline's medians above:

| | empty context | 6.7K context |
|---|---|---|
| generated tokens/s, no drafting | 37.6 | 35.5 |
| generated tokens/s, drafting | 49.4 | 50.6 |
| first token of a cold prompt, s | 0.2 | 2.5 |

Progress against it is tracked in the
[first milestone](https://github.com/defilantech/dluth/milestone/1).

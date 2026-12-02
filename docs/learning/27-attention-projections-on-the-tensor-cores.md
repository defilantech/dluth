# 27. Reading a prompt: attention's projections on the tensor cores

Note 26 read prompts in wide sweeps and put the experts of many positions on the tensor cores there.
That left attention as the largest cost of reading a long prompt, and it still ran sixteen positions at
a time on ordinary threads. This note is about the first part of attention that pays to do otherwise:
its matrix products, which are the same kind of arithmetic as the experts'.

## Where the time went

After note 26, re-reading 4,096 tokens of a text on the GB10 in sweeps of 1,024 took 25.7 seconds, 159
tokens a second. Timing each kind of operation by itself, with the host waiting for the device after
every launch:

| Milliseconds per 4,096 tokens | |
|---|---|
| attention | 16,677 |
| experts | 7,100 |
| everything else | about 2,000 |

And inside attention, in milliseconds:

| Stage | Time |
|---|---|
| scores, queries times keys | 6,185 |
| weighted sum of the values | 3,648 |
| the four query-side matrices | 3,294 |
| key and value projections | 2,152 |
| output product | 1,031 |
| small operations | 367 |

Every one of those but the first two and the small operations is a matrix times a run of vectors: the
same matrix, a different vector for each position. The device operations multiplied them sixteen vectors at a time, which is the
most one launch takes, and each launch read the matrix from memory again. A sweep of 1,024 positions
reads each of the query-side matrices 64 times.

The scores and the weighted sums are matrix products too, but of a different shape: one query against
all the keys before it, which is a product whose two sides are both computed values and whose right side
is a history of thousands of rows. That is the next note's work. This one is about the six projections.

## One product for a sweep

`kernels/bf16_tiles.cu`, with `bf16_tiles.rs` beside it, is one BF16 matrix times hundreds of vectors
on the tensor cores. Its weights go in as they are stored, and each input goes in as three BF16 values
that add up to it exactly, so its result differs from the ordinary kernels' only in the order of the
additions. It is written for exactly this case: one matrix, which stays in a cache across the vectors,
and many vectors, which is what a wide sweep has. Note 26's measurements of the tensor cores apply to
it: one warp per strip of 16 rows, several strips to a warp so that each loaded tile of inputs is used
more than once, and about 11 trillion multiply-adds a second with four strips to a warp.

`CudaOps::attention_of_parts` is attention for a sweep of more than one part, and it does five things
once for the whole run instead of once for each part:

- **The projections.** The queries, the output gate, the relative-position vectors and the sinks are
  four matrices over the same input; the keys and the values are one each, plus the dynamic
  convolution's tap projection where a layer has one; the output product is one more. Each distinct
  input is packed once and multiplied by every matrix that reads it.
- **The per-head steps.** The learned scale and the length limit of each query head, the length limit
  of each key head, the normalization of each value head, the scale of the relative-position vectors,
  and the late factor of each position. Those kernels already indexed by position, so a run of
  positions costs what a batch does.
- **The two convolutions over the last few tokens**, which read the tokens before the batch from a ring
  of recent ones. The ring has `taps - 1 + 16` slots, and a convolution given a whole sweep needs only
  the `taps - 1` tokens before it, so the same ring serves: it is the largest batch these kernels take
  that grows, from 16 to 1,024, not the ring.
- **The output product**, one product for the run.

What stays part by part is the scores, the softmax and the weighted sum of the values, sixteen queries
at a time. That is not only because those kernels are the next change; a layer with a window of 1,024
keeps 1,039 rows of keys and values, and a sweep of 1,024 positions stored before anyone attended would
take rows that its first queries still see. So each part's rows go into the history just before that
part attends, as they did part after part, and the histories and the rings end where they ended before.
The output gate is applied to each part as that part finishes: it is element by element, so a whole-run
call would save a launch per part and share no arithmetic.

A sweep of sixteen positions or fewer never goes there. That is every step of generation, one position
and up to fifteen guesses, and note 26 measured what happens when a step of generation is sent to the
tensor cores: generating with two guesses fell from 36.7 to 32.2 tokens a second.

## What it bought

The same probe as note 26, on the same text, re-reading 4,096 tokens in sweeps of 1,024, in
milliseconds:

| Stage | Before | After |
|---|---|---|
| the four query-side matrices | 3,294 | 867 |
| key projection and convolution | 1,108 | 531 |
| value projection and convolution | 1,044 | 535 |
| output product | 1,031 | 607 |
| small operations | 193 | 14 |
| scores | 6,185 | 6,347 |
| softmax | 174 | 173 |
| weighted sum of the values | 3,648 | 3,503 |
| all of attention | 16,677 | 12,575 |

The projections together went from 6,477 to 2,540 milliseconds, 2.5 times faster, and the reading of
the same tokens from 25.7 to 21.9 seconds, 159 to 187 tokens a second. The scores and the values did not
move, as they should not have: their kernels are the same ones, sixteen queries at a time. The same
probe at sixteen positions a time gives the same numbers to within about twenty milliseconds, which is
what says that generation's path was not touched.

Measured from outside with `dluth measure` (see `docs/measuring.md`), a cold prompt of 6,742 tokens:

| | Before | After |
|---|---|---|
| First token after | 46.7 s | 39.4 s |
| Prompt tokens per second | 144 | 171 |

Generation did not move. The server before the change and after it, started in turn, twice each, nine
runs a time at an empty context: 36.2 and 35.4 tokens per second before, 36.0 and 35.7 after.

A short prompt pays a little for the packing and the wider products: 47 tokens, three parts, went from
0.33 to 0.34 and 0.35 seconds to a first token, 142 to 137 prompt tokens a second. That is about 14
milliseconds, and the measurement above at 6,742 tokens is what the change is for.

## What 16 bits cost here

Nothing, in principle. The weights are BF16 as stored and the pieces of an input add up to it exactly,
so a product on the tiles differs from the ordinary kernels' only in the order of its additions. The
test model, whose hidden state is 32 and whose queries are 32 per position, both whole tiles, sends its
wide sweeps there: its scores after a text read in sweeps of 40, 3 and 17 moved by 0.0011 in
log-probability against the same positions sixteen at a time, where the model's own bar against the
reference is 0.0044.

The real model, 300 tokens in sweeps of 300, 128 and 64 against one token at a time: the most likely
token's log-probability moved by 0.0005 and the five most likely by 0.0063, where the bars are 0.02 and
0.1. Its scores after a text read in wide sweeps are the ones this note's tests hold it to, and
its text generated with and without the draft head is what plain generation gives.

## What is next

Attention is still 12.6 of the 21.9 seconds, and 9.8 of that is the scores and the weighted sums of the
values. Both are matrix products, and both can be done on the tensor cores: a query against every key it
sees, and sixteen softmax weights against the values of the tokens they weigh. That is the next piece of
[#68](https://github.com/defilantech/dluth/issues/68), done in
[note 28](28-attention-scores-on-the-tensor-cores.md).

## How it is checked

- `bf16_tiles` against the CPU reference, `dluth_kernels::cpu::matvec_bf16`, vector by vector, on the
  inputs as their three pieces give them, so a wrong index cannot hide behind rounding: the shapes of a
  real model's projections, the test model's, matrices of fewer rows than a tile and more, and one, 31,
  32, 33 and 100 vectors. An output no vector fills stays untouched.
- An input that is exactly a BF16, one that needs two pieces and one that needs three come out of a
  pass-through matrix bit for bit. What is not a number stays so, and an infinity stays infinite.
- The wrapper refuses what the kernels cannot take: columns that are not whole tiles, a packed buffer
  too small, a matrix offset past its buffer or not 32-byte aligned, an empty matrix, an output too short
  or inside the inputs or the weights.
- A convolution and `ring_store` given a whole sweep of 1,024 tokens against the CPU reference token by
  token, across calls, with the model's own ring; and one token more than 1,024 refused.
- The test model reading 60 tokens in sweeps of 40, 3 and 17 against the same tokens sixteen at a time,
  every position's scores at the bar of four times the reference's own difference, with a count of the
  positions whose attention projections ran on the tensor cores: 640 in the sweep of 40 and 272 in the
  sweep of 17, over the model's 16 layer applications, and none in the sweep of 3. The same test counts
  the waits for the device, which must be part after part's: a change that read something back to the
  host would show there.
- Taking back four tokens of a sweep of 37, and then reading on, against a model fed the same 33
  positions sixteen at a time: the histories and the rings end where they end part after part.
- The real model reading 300 tokens in sweeps of 300, 128 and 64 against one token at a time, at the
  bars above, with the same count of positions on the tensor cores and none for steps of sixteen.
- The draft head beside wide sweeps, told of each part in turn, proposing exactly what it proposes
  beside batches.
- Twenty planted bugs each fail a test: in the kernel and its host side (a piece written where the
  first belongs, three pieces cut to two, each piece taking the same remainder, the input tile read at
  half its stride, every piece in the first tile of vectors, an output's vectors and rows swapped, the
  strips of a warp on the same rows, the vectors past the last written too, a matrix of any width taken,
  the packed buffer's room unchecked, an output inside the packed inputs), and in the model's use of it
  (the sweep never taken, a single part taken, the parts joined in reverse, every part at the sweep's
  first position, the history stored for the whole sweep first, the ring not stored, the late factor of
  position zero, the gate of the first part for every part, half of the output product).

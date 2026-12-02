# 28. Reading a prompt: attention's scores and weighted sums on the tensor cores

Note 27 put attention's projections on the tensor cores and left its scores and its weighted sums as they
were: 6.3 and 3.5 seconds of the 21.9 it took to read 4,096 tokens. Both are matrix products too, a query
against every key it sees and sixteen weights against the values they weigh, and this note is about putting
them there.

## What a tile of sixteen queries can share

The kernels that take the inputs as they are compute one score with a thread walking a product the length of
a head, and one output element with a thread walking every token a query sees. A warp matrix function
multiplies a 16 by 16 tile in one instruction, so the work becomes tiles of 16 queries by 16 keys.

Unlike a projection, and unlike the experts of note 26, the two sides of a score are both computed values,
and the keys are not the same for every query of a step: the query at position p sees the tokens before p,
or the last window of them. A tile of *absolute positions* is what makes the keys shared: a tile serves
every query whose view overlaps it, and the score of the query at position `at` for the token at position p
belongs at entry `at - p` of that query's run, which is where the softmax and the weighted sums already
looked. A query sees the entries below its `seen`, the sink's score at `seen`, and nothing else: every other
element of a tile is dropped as it is written, and no entry is written twice.

Both operands of each product go in as three BF16 pieces that add up to them exactly, and every pair of
pieces is multiplied, so a score or a sum differs from the CPU reference's only in the order of the
additions. That is what lets the tests keep their bar: the tiled path is held to the same bound as the
kernels it replaces, not to a wider one. A tile past the last query, past the last key of the batch's view,
or past the head's own columns is padded with zeros and its outputs are not written, so a head of 8 and a
batch of 1 take the same kernels as a head of 128 and a batch of 16.

The kernels read the history as `store_rows` left it, as plain floats, and split the rows their tiles cover
in shared memory. Nothing about the history changes, and neither the narrow path nor `DevicePass` learns
about the new kernels. The scores go into the same runs of `weights`, the same softmax kernel normalizes
them, and the weighted sums read it back, so the launches of a part stay three.

## Where the parts stop

A layer with a window keeps `window + 15` rows of keys and values, so a sweep's scores cannot be computed for
all its parts before the parts attend: the rows of later parts would take rows that earlier queries still
see. Each part's rows are stored, and then that part attends, as note 27 left the order. The relative-position
term stays the scalar loop it was, added for distances the table reaches: putting it on the tensor cores means
transposing the table or reshuffling a window of it for every tile, and it is about a fifth of what the
scores now cost.

## What it bought

The same probe as note 27, on the same model, reading 4,096 tokens in sweeps of 1,024 with the host waiting
for the device after every launch, in milliseconds:

| Stage | Before | After |
|---|---|---|
| the four query-side matrices | 1,251 | 1,238 |
| key projection and convolution | 902 | 846 |
| value projection and convolution | 864 | 819 |
| scores | 6,121 | 1,371 |
| softmax | 186 | 183 |
| weighted sum of the values | 3,454 | 1,694 |
| output product | 1,716 | 1,544 |
| small operations | 99 | 113 |
| all of attention | 14,592 | 7,808 |

The scores fell 4.5 times and the weighted sums twice, and the stages together 1.87 times, from 14.6 to 7.8
seconds of the reading. The stages this change does not touch moved by up to 10 percent between the two runs;
they are the same kernels, so that is the probe's noise. Its numbers for the scores before agree with note
27's to within 4 percent, which is what says the two measurements are the same measurement.

At sixteen positions a time, generation's path, the same probe gives the same scores (6,142 and 6,178 ms) and
the same weighted sums (3,591 and 3,605 ms) on the two sides: generation keeps the kernels that take the
inputs as they are.

The two trees measured with `dluth measure` in one session, in turn, the same commands as note 27's, from a
clean build of each:

| Dlúth, draft head | Before | After |
|---|---|---|
| 6,742 tokens, first token | 39.27 s | 25.25 s |
| 6,742 tokens, prompt tokens/s | 171.7 | 267.1 |
| empty context, first token | 0.35 s | 0.35 s |
| empty context, prompt tokens/s | 136.2 | 135.6 |
| empty context, generated tokens/s | 36.6 | 36.5 (nine runs, 33.7 to 39.1) |

A long prompt is read 1.55 times as fast. The three long runs took 39.27, 39.25 and 39.27 seconds before,
25.24, 25.25 and 25.27 after. A short prompt reads as before, and a step of generation runs the kernels this
change leaves alone, so its rate is the same within its own spread.

## What is next

#68 asked for the weights to be read once for a sweep's positions, which note 26 did, and for a prompt to be
read faster, which notes 27 and 28 did. What is left of a read is smaller now: the relative-position term on
ordinary threads, the scores of a whole sweep in one pass for the layers that see everything, and the experts,
whose kernels this change does not touch. None of them is this change.

## How it is checked

- Every shape, window, cap and batch the attention tests ran through the kernels that take the inputs as
  they are now runs through the tensor cores' as well, at the same bar: the test model's six heads of eight
  and a batch of one exercise the padding, windows of seven and of one the mask, histories of one, seven,
  ten, twenty, twenty-two, thirty-two and three hundred rows the row index, a layer that sees everything
  the growing view, and the real shape of a head (24 heads of 128, 300 tokens, batches of 16, 1, 7 and 8)
  the sizes a model has.
- The tiled path refuses what the ordinary one refuses, and takes what the ordinary one takes: a batch of
  one, a window of four, the first position of a long history.
- The test model reading 60 tokens in sweeps of 40, 3 and 17 against the same tokens sixteen at a time, every
  position's scores at four times what the reference differs from itself by, with the counts of the positions
  whose scores and weighted sums went to the tensor cores: 640 in the sweep of 40 and 272 in the sweep of 17,
  none in the sweep of 3, and the waits for the device still part after part's.
- The real model reading 300 tokens in sweeps of 300, 128 and 64 against one token at a time: the same most
  likely token, within 0.02, and the five most likely within 0.1; measured 0.0005 and 0.0063. Its steps of 16
  positions count no position on the tensor cores.
- The draft head beside wide sweeps, told of each part in turn, proposing exactly what it proposes beside
  batches, with the counters equal to the prompt's positions that went through a sweep of more than one part.
- Twenty planted bugs each fail a test: in the scores kernel (a token older than the query's view scored over
  the rest of the run, a distance counted from the wrong end, a key row read without its place in the
  history, one piece instead of three, no relative term, no sink, a run of another query, the last partial
  tile skipped, the union of the views one token off, a head's queries read from the next head, every tile
  writing the first tile's keys), in the sums kernel (a weight of the wrong key, the sink weighed as a key, a
  value row read without its place in the history, one piece instead of three, columns past the head's own
  written, every warp summing every tile, the sums starting from an old accumulator), and in the model's use
  of it (the sweep keeping the old kernels, a step of generation reaching the new ones, which the counts of
  the calls that reached them catch).

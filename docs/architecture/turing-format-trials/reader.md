# Reading packed weights during prefill and generation

## Reading packed weights directly in MMQ

In the first direct reader each Turing MMQ thread loads 16 consecutive E2M1 codes and one
six-bit or seven-bit scale into the existing NVFP4 tile. It uses the
same code lookup as decode. The dot product, reduction and FP32 tensor
multiplier are unchanged. This removes a full matrix write and reread
for each short-prompt product. The build option remains off by default.

We ran the same eleven greedy prompts in six fresh engines. The order
was unpacked, expanded, direct, direct, expanded, unpacked. The unpacked
and expanded binaries are the ones from the reverse comparison above.
The direct build uses tree `a9827f24b33d2388dd6b4531ccd7710cce5b43c1`
with the same options as the expanded build. All three ran on the same
250 W Quadro RTX 8000 with the model, context and cache settings above.
We excluded the warm-up and timed the engine's prompt read separately
from generation and startup.

| Order | Layout | Engine ready, s | Mean of ten short prompts, ms | 2,235 tokens, ms |
| --- | --- | ---: | ---: | ---: |
| 1 | Unpacked | 17.68 | 143.7 | 2050 |
| 2 | Expanded | 18.48 | 231.4 | 2054 |
| 3 | Direct | 28.12 | 142.8 | 2057 |
| 4 | Direct | 34.12 | 142.9 | 2057 |
| 5 | Expanded | 17.21 | 231.5 | 2058 |
| 6 | Unpacked | 48.77 | 144.1 | 2056 |

The direct reader saved 88.6 ms per short prompt against expansion
(38.3%). Against unpacked weights it saved 1.05 ms on average (0.7%).
The seven prompts with 50 to 62 tokens took 3 to 5 ms less each.
The other three, with 74, 75 and 101 tokens, took 4 to 9 ms more.
The timings come from the engine log at millisecond resolution. File
reads took 13.3 to 46.5 seconds, so startup costs remain uncertain.

All six runs returned the same 618 greedy tokens. All 23 Linux Turing
tests passed. The new MMQ test matched ordinary blocks bit for bit
for both scale widths at 1, 7, 16, 33, 55, 101, 128, 257, 474 and
475 tokens. The Windows CUDA 13.5 prompt and block targets built.
GPU tests ran on Linux. We did not rerun the full KLD suite.

We repeated the conversation and 2,048-token benchmark in ABBA order.
Each run generated 1,072 tokens. Direct runs used one extra speculative
window and accepted one fewer draft.

| Order | Layout | Tokens/s | Decode ms | Windows | Prefill ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Unpacked | 57.9131 | 18510.5 | 404 | 2006 |
| 2 | Direct | 57.9807 | 18488.9 | 405 | 2010 |
| 3 | Direct | 57.9795 | 18489.3 | 405 | 2010 |
| 4 | Unpacked | 57.8512 | 18530.3 | 404 | 2010 |

Mean decode was 57.98 tokens/s direct and 57.88 unpacked. The 0.17%
difference is small compared with the spread across earlier runs.
GPU weight memory fell by 344.8 MiB. The FFN cache again grew by
340 MiB, leaving 4 MiB more free. To measure how much context the
smaller weights can buy, hold the FFN cache at the same size in both
builds and compare KV capacity.

The direct reader results, patches, commands and binary hashes are in
`build/format-lab/direct-trials.tar.xz` with SHA-256
`28bbd7026b60019d66c822a4e9cd86a029cdb3fe8e0ac8a35e596e087fbc86e3`.

## Tuning the packed reader for 74 to 475 tokens

The tile sweep used synthetic weights and activations at the seven matrix
shapes in the Qwen pack. We timed 23 prompt lengths on the RTX 8000.
Changing the tile width rarely helped and sometimes changed the order
of floating-point additions in split reductions. We kept the engine's
tile selection and reduction order.

The tuned reader looks up positive and negative E2M1 values and uses
the sign bits to select four bytes at once. Each thread reads a pair
of adjacent bytes for its scale. The last thread in each 16-scale group
reads the previous byte and the final one, so even the last read in
the matrix stays inside the allocation. The weights on disk and the
packed representation in memory stay the same.

We timed eight variants twice in reverse order, weighting each shape
by its frequency in the model. The lookup and scale changes together
reduced the mean of the per-length time ratios by 4.9% relative to the
first direct reader. Vector stores changed that estimate by only 0.02
percentage points and would require stronger alignment guarantees.
The selected implementation keeps scalar stores. These isolated timings
include MMQ alone. The engine can use FP16 for some products at 475 tokens.

### Full-model prefill results

We ran Qwen3.8 on the same RTX 8000 at 250 W with the same settings.
Tree `ca2d31933f9bd09417b86a9df89fe3f08a7267fa` changes the packed
tile reader and its tests. The unpacked and first direct binaries match
the preceding trial. For each of the 23 additional prompts, we took
the beginning and final 32 tokens of the long request to form an input
of the specified length. Each generated 16 greedy tokens. We measured
the engine's prompt read time, excluding startup and generation.

| Order | Layout | Mean across 23 lengths, ms |
| --- | --- | ---: |
| 1 | Unpacked | 401.43 |
| 2 | First direct | 419.57 |
| 3 | Tuned | 409.87 |
| 4 | Tuned | 409.96 |
| 5 | First direct | 419.61 |
| 6 | Unpacked | 401.39 |

Each length has equal weight. The tuned reader cut mean prefill time
from 419.59 to 409.91 ms (2.31%). Unpacked weights averaged 401.41 ms.
The tuning improved every tested length over the first direct reader
while retaining the 344.8 MiB reduction in weight memory. The largest
remaining gap was at 352 and 384 tokens, about 4.1% behind unpacked.
At 475 tokens the FP16 cutoff applies to eligible products.

| Tokens | Unpacked ms | First direct ms | Tuned ms |
| ---: | ---: | ---: | ---: |
| 74 | 153 | 161 | 155 |
| 80 | 155.5 | 164 | 157 |
| 81 | 155.5 | 163 | 158 |
| 96 | 179 | 183.5 | 179.5 |
| 101 | 196.5 | 200.5 | 195.5 |
| 112 | 198.5 | 203.5 | 199 |
| 113 | 200 | 202 | 200 |
| 128 | 222 | 229.5 | 227.5 |
| 129 | 221 | 229 | 226 |
| 160 | 281 | 300 | 288 |
| 192 | 322.5 | 339 | 331 |
| 224 | 364.5 | 376.5 | 367 |
| 256 | 408.5 | 429.5 | 422 |
| 257 | 409 | 429 | 420 |
| 288 | 473 | 496.5 | 482.5 |
| 320 | 526 | 547 | 533 |
| 352 | 587 | 624.5 | 611 |
| 384 | 598.5 | 634 | 623 |
| 385 | 598.5 | 634.5 | 620 |
| 416 | 701.5 | 723 | 702 |
| 448 | 710 | 734 | 712 |
| 474 | 786 | 824.5 | 810 |
| 475 | 785.5 | 822.5 | 809 |

All 986 greedy tokens matched across all six runs and 34 prompts.
The packed MMQ kernel matched ordinary blocks bit for bit at 28 lengths
for each scale width. All 23 Linux Turing tests passed. The Windows
CUDA 13.5 prompt target built. We did not repeat full KLD validation.

We repeated the conversation and 2,048-token prefill benchmark with
both packed readers. All four runs used 15,103,843,904 GPU weight bytes
and accepted 667 drafts in 405 windows to produce 1,072 tokens.

| Order | Reader | Tokens/s | Decode ms | Prefill ms |
| --- | --- | ---: | ---: | ---: |
| 1 | First direct | 57.8918 | 18517.3 | 2014 |
| 2 | Tuned | 57.9247 | 18506.8 | 2018 |
| 3 | Tuned | 57.8765 | 18522.2 | 2013 |
| 4 | First direct | 57.8781 | 18521.7 | 2014 |

The change from 57.88 to 57.90 tokens/s is within run-to-run variation.
Keep the tuned reader for packed builds. Leave packing off by default
because of the remaining 2.1% mean prefill cost at 74 to 475 tokens.

The local archive `build/format-lab/tuned-trials.tar.xz` contains the
sweeps, source patch, timings, binary hashes, test logs and greedy tokens.
Its SHA-256 is
`4de30571dc659ef98e640dae1a816924a7336d1072b9b8e8cab77537359e03b7`.

## Signed lookup during generation

We tested the tuned reader's signed E2M1 lookup in the Turing decode
kernels. It decodes eight consecutive nibbles per 32-bit word. Ordinary
blocks still need a permutation to put the low and high nibbles in
activation order. Packed planes already store consecutive codes.
Scales, activation quantization, dot products and reduction order stay
unchanged.

We screened eight combinations of code lookup, half-based scale
conversion and paired scale reads on the seven model shapes. The first
baseline measurement ran cold. We repeated the baseline and signed
lookup alone after a warm-up in ABBA then BAAB order. Each measurement
used 96 launches after 12 warm-ups. At width four the weighted kernel
time fell 1.14% with ordinary blocks, 1.55% with six-bit scales and
1.84% with seven-bit scales. All active output hashes matched.
A separate device test checked every four-nibble input in each half
of a word against the integer table, including negative zero. All
65,536 combinations matched in each half.

The candidate tree is `31db2af059d7ff8263372578b2edeb17520a04f8`.
The unpacked baseline uses the earlier off build
(`74009ab16ba2cab31979e03b913d4c06d8b69531`). The packed baseline
uses the tuned reader (`ca2d31933f9bd09417b86a9df89fe3f08a7267fa`).
All four runs produced the same 618 greedy tokens over eleven prompts.
The following times come from one pass per build. First token means the
first token received from the native engine, averaged over ten short
prompts. Total time includes generation and the long prompt.

| Weights | Lookup | First token, ms | Total, s |
| --- | --- | ---: | ---: |
| Ordinary | Original | 193.54 | 14.277 |
| Ordinary | Signed | 192.73 | 14.203 |
| Packed | Original | 196.34 | 14.253 |
| Packed | Signed | 189.51 | 14.093 |

We ran the same conversation and prefill command in two ABBA comparisons
on the 250 W Quadro RTX 8000, first ordinary, then packed. The model
and all settings stayed fixed. All runs generated 1,072 tokens.

| Weights | Lookup | Tokens/s | Decode ms | Windows | Prefill ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary | Original | 57.9622 | 18494.8 | 404 | 2005 |
| Ordinary | Signed | 58.3897 | 18359.4 | 404 | 2011 |
| Ordinary | Signed | 58.3741 | 18364.3 | 404 | 2012 |
| Ordinary | Original | 57.7627 | 18558.7 | 405 | 2011 |
| Packed | Original | 57.8934 | 18516.8 | 405 | 2013 |
| Packed | Signed | 58.6568 | 18275.8 | 404 | 2012 |
| Packed | Signed | 58.6000 | 18293.5 | 404 | 2011 |
| Packed | Original | 57.9497 | 18498.8 | 405 | 2012 |

The signed lookup improved mean decode by 0.90% with ordinary weights
and 1.22% with packed weights. Some of the difference comes from one
extra speculative window in three baseline runs. The mean time per
window also fell, from 45.80 to 45.45 ms with ordinary weights and
45.70 to 45.26 ms packed. The signed lookup now serves both layouts.
Packing remains opt-in.

All 23 Turing tests passed on Linux. The Windows CUDA 13.5 targets
built. We checked bit equivalence and greedy responses for this change
and did not repeat the full KLD suite.

The local archive `build/format-lab/response-trials.tar.xz` holds
the screening variants, lookup checks, patches, commands, binary hashes,
timings, greedy tokens and test logs. Its SHA-256 is
`b708f644c705e2091104cb0905d2b46b7eb1a3589e7865cf141378537ff008c5`.

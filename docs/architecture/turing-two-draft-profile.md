# Where two-draft decode spends its time

On 2026-12-13, main-model verification took 87.7% of decode time on
`ebaba3d33`. Each pass cost about 42 ms. Prose needed 64 passes to
produce the same number of tokens that structured output produced in 45.
The difference tracked how often the main model accepted drafts.

## Wall time

Each row covers two requests and 126 tokens after the first token of each
response. Throughput divides that token count by total native decode time.
The last stage includes sampling, output handling, state updates and drafting.
Timers outside these stages account for another 1.9 ms across all six requests.

| Prompt | Passes | Drafts accepted / offered | Verification ms | Last stage ms | Decode ms | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| Structured | 45 | 84 / 86 | 1651.7 | 233.8 | 1886.1 | 66.80 |
| Conversation | 55 | 72 / 106 | 2019.5 | 284.3 | 2304.5 | 54.68 |
| Prose | 64 | 62 / 123 | 2351.5 | 326.1 | 2678.1 | 47.05 |
| Total | 164 | 218 / 315 | 6022.7 | 844.1 | 6868.7 | 55.03 |

The scheduler used six one-row passes, one two-row pass and 157 three-row
passes. It generated 316 drafts and offered 315. Acceptance counts can
include tokens past the output limit. The six responses yielded 214 tokens
beyond one per pass.

## GPU time

The separate CUPTI run recorded 225,862 kernels with no dropped records.
Decode took 6952.9 ms, 1.2% longer with tracing. Both runs made the same
window and acceptance decisions. The table averages kernel durations
across 151 three-row CUDA graph replays. It excludes passes outside graph
replay and the 0.418 ms mean gap time within each graph.

| Main-model work | ms per replay |
|---|---:|
| SwiGLU gate and up projections | 13.128 |
| Gated DeltaNet projections | 7.135 |
| Feed-forward down projection | 6.731 |
| Output head | 3.131 |
| Attention projections | 2.158 |
| Recurrent kernels | 1.831 |
| Normalization and quantization | 1.331 |
| Layout conversion | 0.653 |
| Attention decode | 0.458 |
| Other | 0.123 |
| Total | 36.679 |

Feed-forward projections accounted for 54.1% of verification kernel time.
Across 304 draft graph replays, one draft averaged 1.993 ms, including
1.146 ms for Q8 matrix products and 0.735 ms for the reduced output head.

Between consecutive three-row replays in the same request, 144 intervals
contained two draft graphs and one Gated DeltaNet state commit each.
They averaged 5.606 ms, including 3.986 ms of draft kernels, 0.864 ms
of commit work and 0.536 ms of other kernels. No draft kernel overlapped
the commit. These steady intervals omit request boundaries and shorter
windows, so their mean exceeds the overall last-stage average of 5.147 ms.

## Setup and checks

Linux Release build on a Quadro RTX 8000 48 GB at 250 W. The native
client used Qwen3.8-27B QUASAR NVFP4 with GPU-resident dense matrices,
host embeddings, greedy sampling, seed 42 and draft logging.

```text
--spec 3 --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0
```

Each run started a fresh process, warmed up with one structured request,
then generated 64 tokens per request. Input lengths were 99, 39 and 20
tokens respectively. No prompt tokens were reused. All twelve timed
outputs matched the saved reference token IDs byte for byte. This short
profile does not measure long-context performance or compare engines.
We did not repeat the BF16 quality suite.

- Engine SHA-256 `0ed35d1cda68fca3ce9130fd85f5119a9f8bd9220f2e19388cc3de62fca8050d`
- Private evidence archive SHA-256 `e0440b44e047da2348c5ea828fa63ac91e5e2ab1468e7df161de80bd7b381e9e`

## Deferring the state commit wait

On 2026-12-13 we tested a change to the single-session MTP path in
`src/dense/session.cpp` on the same RTX 8000 at 250 W. Baseline A was
`9ca1ec729`. Candidate B changed only `draft_begin` on sm_75. It passed
`true` to `settle` and called `join_commit` after queuing the draft chain,
including on error returns. The commit reads dedicated recurrent rows
while the drafter updates its own history.

Each leg used the setup above in a fresh process. The dense model has
no expert tiers. All 24 timed outputs matched the saved token IDs.
Each leg took 164 passes and accepted 218 of 315 drafts.

| Run order | Decode ms | Tokens/s | Last stage ms per pass |
|---|---:|---:|---:|
| A | 6859.4 | 55.107 | 5.102 |
| B | 6859.4 | 55.107 | 5.077 |
| B | 6869.4 | 55.027 | 5.086 |
| A | 6882.7 | 54.920 | 5.174 |

The first two totals match at 0.1 ms precision despite different
individual request times. Pooled throughput rose from 55.013 to 55.067
tokens/s. The 0.10% difference was smaller than the 0.34% spread between
baseline runs. We kept the original code.

A separate candidate trace showed why the potential saving was small.
Across the same 144 intervals, the commit overlapped other kernels by
0.197 ms on average, including just 0.037 ms inside the two draft graphs.
The commit itself averaged 0.886 ms. The earlier baseline trace showed
zero overlap. These trace timings are diagnostic and excluded from ABBA.

The private archive contains both session sources, build logs, drivers,
raw timings, token IDs and the candidate trace.

- A executable SHA-256 `e357de3ff4aa409fe418da141fd0cd1879f19a717d867fe225f5bf9c14f45d5a`
- B executable SHA-256 `5acd22bc675f10601a7695c2cfe99a40b46e5cca742ea741ff8712da33331576`
- Archive SHA-256 `784ef59aa39cff64dcaf2c4cb898923c751e39ff4b6105a990c18bcf22aee50e`

## Three-row SwiGLU bandwidth

On 2026-12-13 the full three-row SwiGLU projection reached **95.9% of
the packed read rate** and 88.5% of the contiguous read rate on the
Quadro RTX 8000 at 250 W. The gap between the two read patterns makes
weight layout worth testing before spending more time on arithmetic.

| Work per call | Median µs | Effective GB/s |
|---|---:|---:|
| Contiguous 16-byte reads across rows | 183.69 | 545.87 |
| 16-byte reads within each row | 194.51 | 515.49 |
| Packed scales and codes within each row | 199.19 | 503.38 |
| Full SwiGLU including the Q8 layout split | 207.66 | 482.85 |

All four tests read the same two synthetic 17,408 × 5,120 NVFP4 matrices.
The numerator counts 100,270,080 weight bytes once per call. This measures
useful throughput. Physical DRAM traffic can differ. The read kernels
summed the data and wrote a checksum per warp. All matched the CPU sum.
The packed test followed the projection's assignment of four threads per
36-byte block. Each thread read one scale byte and two 32-bit code words.
The timing gaps include differences in indexing, reduction and stores.
They cannot isolate arithmetic cost.

Each of two processes ran the four tests from the bottom of the table
up and then back down. Each measurement used CUDA events over 512 calls
after at least 45 ms of warm-up. The table uses all four measurements per
test. The first projection took 212.07 µs, versus 207.42–207.88 µs for
the rest. A similar first-run delay appeared in the comparison below.
Clock ramp-up is possible. No sample showed thermal throttling.

### Wider thread blocks

A short follow-up compared packed reads with 128 and 320 threads per
output. The latter read all 320 groups in one pass and cut read time
from 199.23 to 187.63 µs. In the full projection, the extra threads
wrote partial products to shared memory so the first 128 threads could
sum them in the original order. That version took **3.83% longer**.

| Run order | Threads | Full projection µs |
|---|---:|---:|
| A | 128 | 211.33 |
| B | 320 | 217.54 |
| B | 320 | 217.73 |
| A | 128 | 207.87 |

Both builds passed the GPU parity test and matched all five frozen
SwiGLU hashes. Every timed projection produced `e8e94195059e79cc`.
We kept the kernel from `68d4ffc66` and skipped an engine comparison.
The private archive contains both kernel sources, drivers, timings,
GPU samples and parity logs.

- A source SHA-256 `7582953991b30d4cf84f1c354c068910357f64ca84859ab5dcf50dd3ff40827f`
- B source SHA-256 `7cd386d53c9898732668539ff2df8d59e0ceed61498d210ac6c2113257579dff`
- Archive SHA-256 `2460430eb998256438599c3c77f899e0d7eec840e99e44ded5ad12b176a58968`

## Separating weight codes and scales

On 2026-12-13 we tested two layouts on the same Quadro RTX 8000 at
250 W. Moving the four scale bytes from each 36-byte NVFP4 block to
the end of its matrix cut three-row SwiGLU time by **1.85%**. Putting
the scales at the end of each row instead increased time by 1.81%.
Each thread loaded eight code bytes together and one scale byte.
Both layouts kept the original 128 threads and reduction order.

The synthetic gate and up matrices each had 17,408 outputs and 5,120
inputs. The benchmark rearranged weights on the host before timing and
verified that reversing the operation restored every byte. The pair still
occupied 100,270,080 bytes. CUDA events timed 512 full projections after
at least 45 ms of warm-up per width. The timings include the Q8 activation
split. Each ABBA series followed an untimed baseline process.

| Three-row screen | Original A1 µs | Split B1 µs | Split B2 µs | Original A2 µs |
|---|---:|---:|---:|---:|
| Matrix | 207.34 | 203.73 | 203.37 | 207.42 |
| Row | 207.27 | 211.29 | 210.86 | 207.37 |

We repeated the matrix comparison across four widths in ascending order
in each process. Time saved uses the mean of each build's two legs.

| Rows | Original A1 µs | Matrix B1 µs | Matrix B2 µs | Original A2 µs | Time saved |
|---|---:|---:|---:|---:|---:|
| 1 | 199.71 | 196.64 | 196.67 | 199.76 | 1.54% |
| 2 | 202.80 | 199.05 | 199.06 | 202.69 | 1.82% |
| 3 | 207.09 | 203.42 | 203.41 | 207.82 | 1.95% |
| 4 | 218.14 | 213.07 | 213.04 | 218.66 | 2.45% |

All timed output hashes matched at each width. We adapted the GPU test
to supply rearranged weights only to SwiGLU. The separate gate and up
products used the original weights. The matrix layout matched those
products followed by activation byte for byte and reproduced all five
frozen SwiGLU hashes. The three-row kernel used 63 registers per thread
with zero spills.

These are synthetic kernel results. Applying the measured 1.95% saving
to 13.128 ms of gate and up work in a 42 ms cycle suggests about 0.26 ms
per three-row cycle, or 0.6%. Engine throughput and load time remain
unmeasured for this layout. The loader and model pack are unchanged.

Baseline A used `a2d144925`. The private archive includes the sources,
build commands, GPU samples, timings and parity results. The candidate
used `LAYOUT=1` for the matrix and `LAYOUT=2` for the row.

- A source SHA-256 `7582953991b30d4cf84f1c354c068910357f64ca84859ab5dcf50dd3ff40827f`
- B source SHA-256 `90ef326b8a04fc572a8fda70f0ff511439f7bc86248c98a597af3f72b51309d8`
- Archive SHA-256 `2a318d11d55d1154bd3463f9462a3a320fb57cb4501cf00d8ead493b205b53e8`

## Prompt cost of separating scales

We kept the original weight layout. On 2026-12-13 the matrix split
reproduced every prompt output hash, but a single projection took
23.1% longer at 1,023 rows. Prompt processing and decode share these
weights. The estimated 0.6% decode saving does not justify changing
the loader with this regression unresolved.

The test used one synthetic 17,408 × 5,120 gate or up matrix on the
Linux Quadro RTX 8000 at 250 W. A used the packed layout at `57e7c184b`.
B used the matrix split with one 64-bit code load per 16 weights in
the quantized matrix multiplication kernel (MMQ). Each leg held one
compressed weight copy on the GPU. The FP16 path used its usual temporary
conversion buffer with caching disabled. The host verified the split by
reversing it before upload.

Each process visited the sizes below in order. CUDA events timed ten
products after ten warm-ups per size. Timings exclude input quantization,
host repacking, the SwiGLU activation and the rest of the model. The FP16
times include weight conversion and the unscaled cuBLAS product. The
change column compares mean elapsed time across the two legs per build.

| Rows | Path | A1 µs | B1 µs | B2 µs | A2 µs | Change |
|---:|---|---:|---:|---:|---:|---:|
| 39 | MMQ | 381.6 | 407.1 | 408.1 | 380.8 | +6.94% |
| 99 | MMQ | 773.6 | 765.2 | 766.6 | 772.7 | −0.94% |
| 512 | MMQ | 3260.0 | 3275.5 | 3253.2 | 3259.0 | +0.15% |
| 1023 | MMQ | 5113.8 | 6395.7 | 6117.3 | 5050.3 | +23.11% |
| 1024 | FP16 | 2667.5 | 2660.0 | 2666.7 | 2650.4 | +0.17% |
| 1025 | FP16 | 3033.9 | 3028.1 | 3029.9 | 3013.7 | +0.17% |
| 2048 | FP16 | 4982.7 | 4987.7 | 4958.0 | 5002.4 | −0.39% |

We repeated the MMQ comparison with two 32-bit code loads in B.

| Rows | A1 µs | B1 µs | B2 µs | A2 µs | Change |
|---:|---:|---:|---:|---:|---:|
| 39 | 377.4 | 393.7 | 393.4 | 382.6 | +3.56% |
| 99 | 774.6 | 776.4 | 773.8 | 759.1 | +1.08% |
| 512 | 3245.2 | 3338.4 | 3280.9 | 3241.0 | +2.05% |
| 1023 | 5055.0 | 6393.4 | 5973.7 | 5146.6 | +21.23% |

At 1,023 rows the split timings varied by up to 420 µs within a pair.
Even the fastest split run took over 800 µs longer than the slowest
baseline. Several MMQ variants reached 255 registers per thread in both
builds. We did not isolate the cause. No sample showed thermal throttling.

SHA-256 hashes covered every output float and, for FP16, the row
exponents. They matched across all four legs at each size in both
comparisons. This checks layout parity within each path. It does not
establish that switching paths preserves model quality.

The private archive contains sources, build commands, executable hashes,
GPU samples, resource reports, timings and output hashes. Its SHA-256 is
`9d94e04712bba825211fb01ae88b2c1ca6f8ce9bba5d5b3d4c770083f6453dfb`.

The [medium-prompt experiment](turing-medium-prompt.md) kept the packed
layout and compared MMQ and FP16 at identical lengths.

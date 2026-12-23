# Faster verification on Turing

On 2026-12-22 we compared Qwen3.8 27B builds on a Quadro RTX 8000 at
250 W. The baseline uses the packed weights from [the scale conversion
trial](results.md). The two changes below affect three- and four-token
windows. Single-token generation and the Blackwell kernels stay on
their existing paths.

## Pack the activations once

The normalization kernel writes the Q8 codes together, followed by
their scales and sums. A projection that receives its own scratch
buffer as input can read the data immediately. This saves one copy per
projection, including repeated copies when several projections share
the same normalized input. Products that receive ordinary Q8 blocks
still do their own conversion.

At 5,120 columns and four rows, the original packing took 6.56 µs
and the new layout took 6.57 µs (40.9 logical GB/s). The saving comes
from the copies that disappear downstream. Reordering the new bytes
back to the original layout reproduced every code and scale. The
normalized values matched exactly. Across the CPU checks the largest
absolute difference was 0.00519 on large synthetic values. Maximum
relative error with a 0.01 denominator floor was below 2.45e-7.
The frozen reference hash was `12bfef70e65ddfe0`.

## Keep each recurrent head in one block

The previous Gated DeltaNet kernel used four blocks per value head
and a second kernel to normalize the output. The new path uses four
groups of 128 threads in one block. The groups share raw outputs and
sum the four partial results in their original order. This avoids
writing the intermediate values to global memory. The separate kernels
remain available for segmented windows, profiling with timestamps and
callers that ask for the raw output.

In a standalone screen each timing covered 512 calls. We ran the two
versions in both orders, collecting ten timings per width and version.

| Tokens | Previous mean, µs | Fused mean, µs | Time saved |
| ---: | ---: | ---: | ---: |
| 3 | 34.56 | 26.09 | 24.5% |
| 4 | 42.54 | 30.45 | 28.4% |

The output, Q8 bytes and final state matched the two-kernel path.
The floating-point hash stayed at `11fc5c45a76b47c2`. Against the
CPU reference the largest output errors were 4.28e-7 absolute and
0.0815 relative. State errors were at most 2.04e-8 absolute and
0.125 relative. Values close to zero can give a large relative error
at this absolute scale.

## Engine results

Each pair ran in ABBA order with `basalt-bench -t conv -p 2048`,
seed 42, four-token MTP, FP16 KV, one slot and no prompt reuse. Each
row averages two runs. The Q8-only build appears twice because we
measured it again as the baseline for the second change.

| Comparison | Build | Tokens/s | ms/window | Windows/s |
| --- | --- | ---: | ---: | ---: |
| 1 | Original packed reader | 58.706 | 45.199 | 22.124 |
| 1 | Direct Q8 packing | 59.172 | 44.843 | 22.300 |
| 2 | Direct Q8 packing | 59.218 | 44.809 | 22.317 |
| 2 | Direct Q8 packing and fused recurrence | 59.913 | 44.289 | 22.579 |

In run order, the first comparison measured 58.6639, 59.1677, 59.1768
and 58.7484 tokens/s. The second measured 59.2806, 59.9388, 59.8863
and 59.1553 tokens/s.

Direct packing improved throughput by 0.79%. Fusing the recurrence
added 1.17%. The first and last builds differed by 2.06% across the two
comparisons. All eight runs generated 1,072 tokens in 404 windows and
accepted 668 drafts. Proposals varied from 1,083 to 1,093. The first
baseline prompt took 2,105 ms, about 100 ms longer than the other
runs. We did not establish the cause. The decode timings exclude it.

In separate greedy checks, all four passes over 11 requests returned
the same 618 tokens and stop reasons. The story prompt took 53 windows
each time, with 97 to 103 draft proposals. Total decode time across
the 11 prompts went from 10.071 to 9.992 seconds in the first pair and
from 10.016 to 9.877 seconds in the second. These are single passes.
The [paired BF16 comparison](../../precision/qwen38-27b.md#turing-verification-windows)
also found identical scores at both window sizes.

## Drafting trials

We used the direct Q8 build for both comparisons and held the maximum
verification window at four tokens. Each run generated the same 618
greedy tokens on the same 11 prompts.

| Method | Runs | Windows | Decode, s | Replies including prefill, s |
| --- | ---: | ---: | ---: | ---: |
| MTP, 80% acceptance threshold | 2 | 236 | 10.000 | 13.982 |
| MTP, 60% acceptance threshold | 2 | 233 | 9.978 | 13.970 |
| DFlash2, linear verification | 1 | 220 | 20.729 | 24.720 |

Allowing a third draft at 60% acceptance saved three windows. The
12 ms difference in total time was smaller than the spread between
repeats. We kept the 80% threshold.

The test pack contained 85 DFlash2 tensors. We selected them in an
isolated build and used the linear draft path because the Turing
recurrence rejects tree-shaped windows. GPU weights grew from 14.07
to 15.66 GiB. The optional feed-forward cache shrank from 31 matrices
to 20. Every prompt took longer to decode, so we stopped after one
pass. This trial says nothing about a wider tree verifier.

## Branching conversations

We replayed the [five conversations](cache.md) in interleaved order,
then branched twice from earlier turns in each of two threads. The
22 requests used frozen histories, one active slot and the combined
build. The venue brief contained 410 tokens and the engineering brief
1,105. We ran six checkpoints with a 2,048-token threshold, six with
512, twelve with 512, then repeated the first two in reverse order.

| Root threshold | Checkpoints | Tokens reused | Mean first token, ms | All replies, s |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 6 | 0 | 997.0 | 32.080 |
| 512 | 6 | 5,525 | 802.9 | 27.819 |
| 512 | 12 | 5,525 | 802.2 | 27.821 |

All five runs returned the same 648 tokens and stop reasons. At 512,
five requests each reused the 1,105-token engineering brief. First-token
latency fell 19.5% and total reply time fell 13.3%. Across the four
branches alone, the first token arrived in 649 ms on average, down
from 1,125 ms. The twelve-checkpoint trial saved no additional prefill,
so we stopped it after one pass. Different workloads may see a smaller
gain, especially if conversations stay on one thread or share no long
prefixes.

### Keeping independent conversations in host RAM

We held the threshold at 512 tokens and kept six checkpoints. The
first two settings below ran once each. We repeated the fastest one
after checking that its outputs matched.

| RAM budget | Parked slots | Eviction | Reused tokens | Mean first token, ms | All replies, s |
| --- | ---: | --- | ---: | ---: | ---: |
| 1,536 MiB | 4 | Oldest first | 9,302 | 632.7 | 24.052 |
| 1,536 MiB | 4 | Estimated value | 10,277 | 582.6 | 22.959 |
| 4,096 MiB | 8 | Oldest first | 13,580 | 429.8 | 19.597 |

The fastest setting took 19.598 and 19.596 seconds. It reused tokens
on all four branches. Against the 2,048-token default with no explicit
RAM budget, mean first-token time fell 56.9% and total time fell 38.9%.
All four passes reproduced every answer and stop reason. We changed
both the RAM budget and slot limit, so these runs cannot isolate their
individual effects.

For similar interleaved workloads with spare host RAM, the measured
options were `--prompt-cache 6 --prompt-cache-root 512`,
`--conversation-cache-mib 4096 --conversation-cache-slots 8` and
`--conversation-cache-eviction lru`. The first run logged 4,084 MiB
parked at one restore. Allow for page-locked RAM while the engine
keeps those conversations. No service defaults changed. The timings
exclude startup. Reading the GPU weights alone took 46.4 seconds in
one run, so these savings apply to a warm engine.

## Reproduction

The original engine used the source from `74ad2d62b`. The Q8 engine
used build tree `8adf78fcae40bb82a664afe19069fe98e74d7156`. The
combined build used `2d330496c1c25fe40a9df554513dc24d2804a82f`.
All 23 Linux SM75 tests passed. The integrated GDN test measured
26.58 µs at three rows and 30.76 µs at four (178.6 and 157.9 logical
GB/s). We compiled the affected targets for SM75 on Windows. GPU
execution was on Linux only. We did not test Blackwell.

The local archive `build/format-lab/hour-trials.tar.xz` contains the
patches, test fixtures, binary hashes, timings and token comparisons.
Its SHA-256 is
`d56145db174152316089ab9b65b1e36144182d80e2ec1bb99aa0f65ce3a2483d`.

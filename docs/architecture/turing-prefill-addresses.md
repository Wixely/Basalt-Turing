# Turing shared-address prefill

Measured 2026-12-08. Review 2026-12-15. Owner: agent.

Explicit shared-memory offsets reduce 256K prefix time by 6.63% and total
request time by 6.49% against the [compact layout](turing-prefill-compact.md).
Decode is unchanged within the observed spread. This compares two Sandstone
builds using the same weights; it is not a new paired llama.cpp comparison.

## Change and provenance

The compact stage retains its 48 query/head rows and two 32 x 256 FP16
tiles. Tile addresses remain 32-bit shared byte offsets through vector
stores and both forms of `ldmatrix`. Query packing, MMA, masking, softmax
and PV accumulation keep their previous operation order. The shared
interface retains pooled strides and split buffers. Blackwell keeps its
original implementation.

Source commit: `e6afd832`, based on `a1081125`.
Candidate executable SHA-256:
`955993029374cd9678df6f368f83bc27a0707e9a77147cdebb95c1a414019891`.
Baseline executable SHA-256:
`9d2e3a68de1a02ee93313a5db26033f05e88aa0106d6e860f5894da96174e26e`.
The candidate uses the normal CMake kernel target and normal link command,
with a separate output pathname frozen throughout measurement. Changed
source SHA-256, normalized to LF:
`30b7d43724b9f8253b60734beccaeec897771de57c77dd8bb6b37187cb2ae014`.
Model provenance follows the [existing comparison](turing-comparison.md#configuration-and-provenance).

The production frame falls from 168 to 48 bytes. Registers remain 255 and
shared allocation remains 32768 bytes per block, so the two-block residency
limit is unchanged. Frame size does not measure spill traffic; the change
does not establish which instruction or memory cost explains the gain.

A clean standalone compile of the frozen translation unit takes 7.314
seconds with `nvcc --time`: NVVM 3.187 seconds and ptxas 2.393 seconds.
This timed object does not replace the measured executable.

## Parity and kernel timing

All three scratch variants pass the existing attention checks, including
the frozen long-prompt hash `559369ee83285287` and long-decode hash
`85c9f4867d13dd69`. The long prompt covers 4096 rows ending at capacity
32768. Its first and last rows match the double reference with maximum
absolute error 0.00000625036108 and relative error 0.000625036108, using a
0.01 denominator floor. Checked relocated rows match their one-row calls
exactly. The [compact report](turing-prefill-compact.md#kernel-parity-and-microbench)
describes the wider frozen parity fixture.

Seven scoped GPU tests pass: window, FP8 head, NVFP4 SwiGLU, GDN,
attention, quantized-prompt rejection and NVFP4 blocks. The last rejection
describes this revision's FP16-only interface. Blackwell baseline and
candidate PTX, compiled from one pathname, are byte-identical. Blackwell
runtime and Windows remain unverified for this change.

Microbench milliseconds per call, ABBA order, at 250 W. Geometry is 24
query heads, four KV heads and width 256, with 4096 rows ending at capacity
262144. Each fresh process performs one warm-up and four event-timed calls.
The cache is contiguous and the earlier idle API remains resident.

| Variant | Baseline A1 | Candidate B1 | Candidate B2 | Baseline A2 |
|---|---:|---:|---:|---:|
| Shared offsets | 913.496521 | 810.398682 | 819.661499 | 914.501099 |
| Reuse one K/V tile | 912.872986 | 1304.788086 | 1304.449341 | 912.548401 |
| Reuse tile and reload queries | 913.336853 | 2976.802490 | 2987.494873 | 915.270447 |

All complete output hashes are `8276722534b655e4`. Shared offsets save
10.83% of kernel time, with 1.14% spread between candidate measurements.
The candidate pair reaches 32.308 and 31.943 logical attention TFLOP/s,
counting causal QK and PV work and excluding softmax and padded work.
The other variants remain outside the repository. Their smaller shared
allocation still leaves the kernel register-limited, and their extra
loads and synchronization do not produce a gain. Their separate costs
have not been isolated. These contiguous-cache results do not measure
the full engine's pooled-cache traffic or establish a hardware ceiling.

## Full 256K request

One RTX 8000, 250 W limit, unlocked clocks, all dense weights on GPU,
FP16 K/V, context 262144, one running request and no prompt cache,
drafting or vision. There are no expert tiers. The earlier API is absent
during measurement and restored afterward; other services are untouched.
The fixture, stage client and engine arguments follow the
[compact comparison](turing-prefill-compact.md#full-256k-request).

Four fresh processes use baseline, candidate, candidate, baseline order.
Each receives 261880 pretokenized input tokens and generates 256 tokens.
There is no warm-up; filesystem caches are retained. Seconds below.
Startup measures engine spawn to readiness inside the container and
excludes container launch. Request timing begins afterward. Prefix
excludes the final prompt token and first selection; TTFT includes them.

| Stage | Baseline A1 | Candidate B1 | Candidate B2 | Baseline A2 |
|---|---:|---:|---:|---:|
| Engine startup | 16.685 | 15.187 | 15.112 | 50.135 |
| Prefix | 823.641 | 769.383 | 769.413 | 824.471 |
| Request to first token | 823.767 | 769.510 | 769.539 | 824.596 |
| Remaining 255 output tokens | 17.902 | 17.901 | 17.903 | 17.903 |
| Total request | 841.669 | 787.411 | 787.442 | 842.499 |

Mean prefix time is 824.056 versus 769.398 seconds; TTFT is 824.182
versus 769.524 seconds; request time is 842.084 versus 787.426 seconds.
Decode means are 17.9025 and 17.9021 seconds, or 70.206 and 70.204 ms per
window. Prefix pair spread relative to each mean is 0.101% for baseline
and 0.0039% for candidate. Two processes per build limit the coverage.

Baseline A2 has a startup outlier: its loader reports 48.2 seconds to read
the GPU share. The cause remains unmeasured. Mean startup is 33.410 versus
15.150 seconds, and startup plus request is 875.494 versus 802.576 seconds.
The outlier remains in these averages; no startup improvement is claimed.

All runs report 261879 prefix rows, zero reuse and 255 subsequent decode
windows without truncation. All 256 token IDs match the earlier frozen
baseline sequence. This checks the repeated-document timing fixture;
semantic quality across 256K remains unverified.

The full run contains 1671 two-second GPU samples, peaks at 59.62 C and
33087 MiB, and reports a 250 W limit throughout. Samples at 100% GPU
utilization include 1590, 1605 and 1620 MHz. Instantaneous power reaches
264.6 W. Thermal slowdown reasons were not sampled in this run.

## Short benchmark and evidence

Four fresh `basalt-bench` processes run ABBA at 250 W with the same idle
API resident. They preserve conversation then prefill order, using
`--spec 1 --seed 42 -t conv -p 2048 -r 1`, FP16 K/V, context 4096, one
running request and prompt cache zero. This is the conversation subset,
not the complete multi-fixture suite.

| Metric | Baseline A1 | Candidate B1 | Candidate B2 | Baseline A2 |
|---|---:|---:|---:|---:|
| Decode ms/window | 34.4697 | 34.5007 | 34.5110 | 34.5189 |
| Decode passes/s | 29.0110 | 28.9850 | 28.9763 | 28.9696 |
| Prefill ms | 3218 | 3214 | 3213 | 3218 |

Each decode has 1072 tokens/windows and ends normally. Prefill has 2110
actual input tokens and zero reuse. Mean decode is 34.4943 versus 34.50585
ms/window, 0.033% slower, smaller than the baseline pair's 0.143% spread.
Mean short prefill falls 0.14%, from 3218 to 3213.5 ms.

Private `residency-*` evidence retains raw commands, build settings,
source snapshots, rejected variants, parity, PTX, measurements and
telemetry. Off-machine `residency-evidence.tar.xz` has SHA-256
`771993479d1ec755acafc8882e76c69ad112dac0367dbe3bdfde962dd0b89528`.
The archive checksum and all 132 input checksums verify. Private service
configuration, model payloads and executables are excluded. API health
and exact Docker Config/HostConfig restoration pass.

Owner agent: evaluate INT8 KV cache and MTP independently before combining
them with this path. Matching chat-reference coverage, semantic 256K
quality, concurrency and Windows runtime qualification remain pending,
owner TBD.

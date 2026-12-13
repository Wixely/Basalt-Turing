# Turing wider MTP verification

Measured 2026-12-08. Review 2026-12-15. Owner: agent.

The Turing backend shares NVFP4 matrix weights across verification widths
three and four, and FP8 vocabulary-head weights across widths two through
four. Each row retains its original accumulation and reduction order.
The existing MTP chain, adaptive verification policy, serving loop and
state commit are reused. FP16 MTP permits `--spec 2..4`; INT8 drafting,
larger widths, DFlash and vision remain rejected.

Runtime and tests: `79ce80fa`, based on `0d787d89`. The previous runtime
is `f3177f57`. Candidate executable SHA-256:
`fa4bfbd4e43552873a7d655185d2cedd8f5aebb81166cbf9e33c7be9b4d8be76`.
Baseline executable SHA-256:
`0dbbde850d3c1eb5889c8d0a7885be4653a2eda0a88b32a4645233c29577e0b9`.
Model and reference provenance follow the
[two-token qualification](../precision/turing-mtp.md).

The FP8 product uses one implementation for independent and shared rows.
Store calls of two to four rows share weight loads and decoding; other
epilogues retain their existing handling. The compiled shared-row kernels
use 49, 56 and 68 registers respectively, 1024 shared bytes and no stack
or local memory. These resource counts do not isolate the cause of the
four-row timing difference. Blackwell source paths are unchanged.

## Profile

The existing external CUPTI collector captures the unchanged executables.
Each process serves three 256-token requests using the existing native
client. Prompt ids start with 42, 43 and 44 to prevent prefix reuse.
The analysis selects 100 consecutive warm main-model graph executions,
including the drafter and other kernels between them. There are no
dropped records. The baseline also has an independent longer-prompt
capture; the table below uses the conversation fixture.

One RTX 8000, 250 W limit, unlocked clocks, context 4096, FP16 K/V,
one request, GPU-resident main matrices, host embeddings and no expert
tiers or vision. The existing idle API remains resident throughout.
Profiling ranks costs; the independent engine comparison measures gains.

Milliseconds per verification window. Width is the configured maximum;
the existing policy can verify fewer rows.

| Component | Baseline max 2 | Candidate max 2 | Candidate max 3 |
|---|---:|---:|---:|
| Main-model verification | 40.929679 | 38.639943 | 45.805216 |
| Vocabulary head, included above | 5.377282 | 2.882245 | 3.340104 |
| Draft generation | 1.988618 | 1.986661 | 3.973992 |
| Other kernels outside graphs | 1.361334 | 1.364295 | 1.374249 |
| Summed GPU kernel time | 44.279631 | 41.990899 | 51.153457 |
| Elapsed interval | 44.711062 | 42.427891 | 51.609113 |

The baseline spends 92.44% of GPU time verifying the main model,
including 47.68% in FFN gate/up and down products and 12.14% in its
vocabulary head. Draft generation takes 4.49%. Sharing head weights
reduces its measured two-token cost by 46.40% in these captures.
Other kernels outside graphs include recurrent commit and history work;
their aggregate is not an isolated commit timer.

## Head microbenchmark

Full vocabulary geometry: 248320 output rows, reduction width 5120,
BF16 activations and FP8 weights. Each process warms up once, then
times eight calls alternating two weight copies. Power remains 250 W.
Baseline / candidate / candidate / baseline, microseconds per call:

| Rows | A1 | B1 | B2 | A2 |
|---:|---:|---:|---:|---:|
| 1 | 2793.956 | 2772.328 | 2764.592 | 2768.504 |
| 2 | 5572.768 | 3163.260 | 3131.508 | 5524.152 |
| 3 | 8386.940 | 3671.960 | 3687.936 | 8351.920 |
| 4 | 11213.775 | 5886.172 | 5893.444 | 11195.176 |

Two-, three- and four-row costs fall 43.27%, 56.03% and 47.43%.
The one-row difference is within baseline spread. Every complete output
hash matches between builds. Weight-rate fields in the raw fixture count
one unique matrix per call; they do not measure physical DRAM traffic.

## Configured-engine comparison

The existing llama.cpp build 12977, commit `1579b0254`, uses the installed
Q4_K_M GGUF and its embedded MTP tensors. Sandstone uses the existing
NVFP4 pack. Weights and continuations differ between engines; this does
not isolate kernel efficiency or establish equal model quality.
Configuration follows the [earlier MTP comparison](turing-llama-mtp.md).
llama.cpp offers at most three drafts, permitting four-token verification.
Sandstone's width two offers one draft; width three offers two drafts.

Each ordinary fixture runs old width two / new width two / new width
three / llama.cpp / llama.cpp / new width three / new width two / old
width two. Each pair therefore has mirrored ABBA order. Every process
serves three requests. Request zero is kept separate; requests one and
two form the warm mean. Each fixture variant starts with the same
42/43/44 leading token in both engines, with zero prefix reuse.
Both use temperature zero, seed 42, normal EOS handling and 256 output
tokens. Decode throughput counts 255 tokens after the first token.

Warm tokens/s, averaged over both processes and both warm requests:

| Fixture | Previous width 2 | New width 2 | New width 3 | llama.cpp MTP |
|---|---:|---:|---:|---:|
| Conversation | 38.95 | 41.26 | 41.99 | 42.87 |
| Prose | 39.36 | 41.57 | 41.42 | 41.74 |
| Longer prompt | 39.90 | 42.07 | 42.88 | 42.78 |
| Structured output | 44.44 | 46.92 | 53.03 | 64.83 |

Width three gains 7.79%, 5.24% and 7.47% over the previous engine.
llama.cpp leads conversation by 2.11% and prose by 0.78%; the longer
prompt's 0.22% Sandstone lead is within observed process spread.
Width two is 0.37% faster than width three on prose.

Structured output also checks new width four, inserted around the
llama.cpp pair in the mirrored order. It reaches 54.23 tokens/s,
22.03% above the previous engine and 2.25% above new width three.
llama.cpp remains 19.56% faster than new width four on this fixture.
New width three gains 19.35% over the previous engine. The configured
prompt lengths are 39, 20, 1954 and 99 tokens respectively; the longer
prompt is a short-context fixture, not a 256K measurement.

The main comparison contains 102 requests across 34 fresh processes.
Each pair has four warm request samples. The main matrices remain on
the GPU, with the same idle two-token API present for every measurement.
There is no model download, second native pack or new container image.

Warm process means at their chronological run positions:

| Fixture | Setting | Runs | First warm mean | Return warm mean |
|---|---|---|---:|---:|
| Conversation | old2 | 1, 8 | 38.9584 | 38.9492 |
| Conversation | new2 | 2, 7 | 41.2982 | 41.2195 |
| Conversation | new3 | 3, 6 | 41.8879 | 42.0881 |
| Conversation | llama3 | 4, 5 | 42.9876 | 42.7608 |
| Prose | old2 | 1, 8 | 39.4372 | 39.2764 |
| Prose | new2 | 2, 7 | 41.5376 | 41.6099 |
| Prose | new3 | 3, 6 | 41.3358 | 41.5038 |
| Prose | llama3 | 4, 5 | 41.7532 | 41.7347 |
| Longer prompt | old2 | 1, 8 | 39.8593 | 39.9402 |
| Longer prompt | new2 | 2, 7 | 42.0795 | 42.0679 |
| Longer prompt | new3 | 3, 6 | 42.8021 | 42.9551 |
| Longer prompt | llama3 | 4, 5 | 42.7640 | 42.8014 |
| Structured | old2 | 1, 10 | 44.4236 | 44.4502 |
| Structured | new2 | 2, 9 | 46.8789 | 46.9699 |
| Structured | new3 | 3, 8 | 52.8893 | 53.1800 |
| Structured | new4 | 4, 7 | 54.1557 | 54.2960 |
| Structured | llama3 | 5, 6 | 64.8009 | 64.8676 |

Here `old2` is the previous two-token engine, `new2/3/4` are candidate
verification caps, and `llama3` offers up to three drafts.

Two prompt variants can emit identical ids while producing different
draft counters. For example, new width-three prose requests one and two
use 120 and 127 windows in both the qualification and forward comparison.
The repeated input variants remain matched across engines and builds.
Conversation request two uses 119 versus 118 windows across its two
width-three processes; the timing-driven policy's contribution is not
isolated. Raw counters and per-request timing are retained.

## Standard benchmark

`basalt-bench -t conv -p 2048 -r 1`, seed 42, context 4096, FP16 K/V,
one request and no prompt cache. Baseline width two / candidate width
three / candidate width three / baseline width two, at 250 W:

| Metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Tokens/s | 40.2037 | 42.7005 | 42.8353 | 40.2211 |
| ms/window | 44.6637 | 51.5505 | 51.3883 | 44.6444 |
| Passes/s | 22.3896 | 19.3984 | 19.4597 | 22.3992 |
| Output tokens | 1072 | 1072 | 1072 | 1072 |
| Windows | 597 | 487 | 487 | 597 |
| 2110-token prefill ms | 3270 | 3273 | 3276 | 3270 |

All runs finish at the stop token. Mean throughput rises 6.35%, from
40.2124 to 42.7679 tokens/s. Decode time falls 5.97%, from 26658.45
to 25065.60 ms. Mean window time rises from 44.65405 to 51.46940 ms,
while output per window rises from 1.79564 to 2.20123 tokens. Candidate
rounds accept 585 of 790 drafts, versus 475 of 588 for baseline; these
aggregate rates combine different draft depths. Prefill changes 0.14%.

A separate single-token ABBA keeps `--spec 1` in both builds:

| Metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Tokens/s | 28.9758 | 28.9801 | 28.9856 | 28.9878 |
| ms/window | 34.5116 | 34.5064 | 34.4999 | 34.4973 |
| 2110-token prefill ms | 3210 | 3212 | 3209 | 3212 |

All runs generate 1072 tokens and stop. Mean window time differs by
0.0013 ms, within baseline spread; no single-token gain is claimed.
First-use results remain separate from warm comparisons. Loader times
vary substantially, including a 52-second candidate load in the standard
benchmark; the cause is unisolated and no startup improvement is claimed.

Telemetry across the complete engine comparison and standard benchmarks
contains 1113 two-second samples. Temperature peaks at 54.75 C and
GPU allocation at 34617 MiB. The limit remains 250 W; no sampled software
or hardware thermal slowdown is active. Clocks remain unlocked.

## Correctness

NVFP4 tests add width three to prefix, scale, residual and SwiGLU checks,
and exercise the cancellation regression at widths one through four.
Frozen full-output hashes remain unchanged. CPU-double references and
graph tests pass. FP8 tests retain all 256 encoding cases and the frozen
full-head hash, then compare every output row at widths two, three and
four against its independent one-row call. Relocation, odd dimensions,
unaligned inputs, tensor scales, per-row scales and existing epilogues
remain covered. The extended full-head hash is `056cfb02c4b5b03d` in
both builds; maximum CPU-double errors are 0.0187236853 absolute and
0.000164176654 relative. All checked failures are zero.

The forced-decode bridge checks two wikitext chunks, 510 rows per setting,
at widths one through four. Every row file is byte-identical to the frozen
baseline, SHA-256:
`ed90d73243eef48d9bf68f881329a9687c6639564df3383b40fff0ee649a9c1d`.
This is a bridge to the previous full qualification, not a new complete
quality-suite run. Matching chat-reference and 256K semantic coverage
remain pending.

Conversation, structured output, prose and the longer prompt each pass
three requests at widths two, three and four: 36 requests and 9216 tokens.
Sequences match across widths and against the frozen previous engine.
Attention and GDN tests pass; unsupported width five and INT8 MTP fail
before readiness. Both changed CUDA translation units compile for sm_75
on Windows with CUDA 12.8. Windows runtime remains unverified.

At the 4096-token admission boundary, all four widths generate the same
eight tokens after a 4080-token prompt. Each refuses a nine-token answer
before inference. The inherited admission guard reserves eight tokens;
its rule and the serving loop are unchanged.

Standalone nvcc phase totals are 1.676 seconds for the changed NVFP4
translation unit and 1.615 seconds for the FP8 head translation unit.
Git-dependent logging and CUDA-include checks pass in the local checkout.
The remote source tree has no Git metadata, so its initial build driver's
lint stage fails after compile/link; the local checks and subsequent
hardware qualification provide the recorded results.

## Serving and remaining work

The verified executable is selected in the existing API with FP16 K/V,
context 4096, one running request and maximum verification width three.
Only the profile's width changes from two to three; Docker configuration
and host settings match before and after the replacement. The running
engine's executable checksum and `--spec 3` are checked directly.
Raw completion retains all 32 checked tokens, chat retains its 17-token
answer, and the streamed completion concatenates to the raw output.
Health reports the model loaded. The previous binary and profile remain
available for rollback. Other applications are left alone.

Width three is the serving compromise: it improves all four fixtures
over the previous engine, while new width two is slightly faster on prose.
Width four helps structured output but regresses the exploratory
conversation fixture. Verification windows take longer even where total
decode time improves, so streaming cadence changes.

Owner agent: investigate the remaining wider-window FFN product cost
and its effect on complete requests. The
[decoded-weight follow-up](turing-decoded-weights.md) measures a small
MTP gain and its single-token tradeoff. The
[activation layout investigation](turing-mtp-activation-layout.md)
checks where structured output loses time at width four. The
[256K MTP comparison](turing-256k-mtp.md) records the full-context timing
fixture and its remaining quality limits.
Matching chat-reference quality, concurrent requests, other packs and
Windows runtime remain unverified.

## Evidence

The private `mtp-wide-*` and `wide-mtp-*` records retain source snapshots,
build/link commands, kernel tests, raw traces, every request, counters,
telemetry and deployment checks. Final token verification reads both
the first `T` record and all subsequent `BT` records. All 19968 native
comparison tokens and all 9216 qualification tokens match their frozen
baselines. Both actual model checksums are reverified after measurement.

The off-machine archive and all 750 manifest entries verify. Archive
SHA-256:
`d3f761720c57c1861283ec433effd766f87f3fc36c7f73f2f2b887aa5c6a272f`.
It excludes model payloads, executables and private service configuration.
After verification, temporary traces and retired compiled prototypes are
removed from the host, reclaiming about 372 MiB. The compressed archive,
qualified executable and rollback executable remain. Only the API remains
among this task's containers; no image pruning is performed.

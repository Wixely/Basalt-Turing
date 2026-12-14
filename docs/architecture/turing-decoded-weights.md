# Turing decoded weight fragments

Measured 2026-12-09. Review 2026-12-16. Owner: agent.

Sharing each decoded NVFP4 weight fragment across verification rows saves
1.09% of decode time per window in the final fixed-policy comparison.
The earlier adaptive-policy prototype improves throughput by 0.56%.
Single-token decode takes 0.18% more time in its final pair. Outputs retain
their checked bits. This is a small MTP gain with an observed T1 cost.

## Change and provenance

The product decodes four integer weight words and their scale before
the activation-row loop. The SwiGLU product does the same for gate and
up matrices. Every row keeps its original integer dot, floating-point
accumulation, reduction and epilogue order, including separate rounding
of the scaled product and residual addition. The Blackwell source path,
public interfaces, model adapter and serving loop are unchanged.

Baseline runtime: `79ce80fa`, documentation `3726cebb`; executable SHA-256:
`fa4bfbd4e43552873a7d655185d2cedd8f5aebb81166cbf9e33c7be9b4d8be76`.
The measured final CMake executable has SHA-256:
`efc8c41a74440ca36cbdce9300190971fe32b4f7a1a2ad730952d8207abb04d0`.
The changed source, normalized to LF, has SHA-256:
`ce20b25db860930da024c3d26547698b70de64a2b564938678c7a61cd3ba4eac`.

The frozen compile copy lacks the final newline. Rebuilding the source
with that newline changes one byte in the nonallocated ELF symbol-string
table; CPU code, CUDA fatbinary and runtime data remain byte-identical.
The measured executable is retained. The archive records both source
copies, builds, complete differences and section checks.

Three-row product register use falls from 62 to 50; four-row use falls
from 63 to 57. SwiGLU remains at 63 and 64 registers. There is no stack
or local memory in these specializations. Resource counts alone do not
isolate the cause of the timing change.

## Microbenchmark

Prototype ABBA microseconds per call, at 250 W. The two real FFN shapes
use NVFP4 blocks and Q8 activations. Each process warms each operation
for 500 ms, then times 512 CUDA-event repetitions. Dense matrices are
larger than L2. The idle API remains resident.

| Operation | Baseline A1 | Candidate B1 | Candidate B2 | Baseline A2 |
|---|---:|---:|---:|---:|
| Gate/up T=3 | 247.580 | 243.746 | 242.380 | 250.948 |
| Gate/up T=4 | 302.035 | 295.568 | 300.983 | 305.424 |
| Down T=3 | 185.496 | 186.168 | 186.741 | 188.239 |
| Down T=4 | 243.592 | 243.750 | 244.780 | 246.922 |

Three-row gate/up saves 2.49%; down saves 0.22%. Counting one unique
weight set per call gives about 400 to 413 logical GB/s for gate/up
and 268 to 269 GB/s for down. These estimates are not measured DRAM
traffic. Raw weight-rate fields count bytes for every activation row
and therefore exceed the unique-weight rate.

All 16 complete output hashes match. An initial shorter timing loop has
large first-to-last baseline drift and is excluded from gain claims.

## Engine comparisons

One RTX 8000, 250 W limit, unlocked clocks, GPU-resident dense matrices,
host embeddings and no expert tiers. The same idle API remains resident.
FP16 K/V, context 4096, one running request and prompt cache zero are used.
The native NVFP4 pack and reference follow the
[two-token qualification](../precision/turing-mtp.md).

Each fresh `basalt-bench` process runs the normal conversation/prefill
order with `--seed 42 -t conv -p 2048 -r 1`. Every conversation generates
1072 tokens and ends normally; prefill processes 2110 tokens with zero
reuse. Final measurements use the normal CMake binary.

The first prototype ABBA uses ordinary adaptive width-three serving.
Baseline/candidate/candidate/baseline throughput is
42.6777 / 42.9458 / 42.7794 / 42.5741 tokens/s. Means are 42.6259 and
42.8626, a 0.56% gain. Mean windows fall from 487 to 484.5 while mean
time per window changes only 0.04%. Draft selection contributes to this
result, so it does not isolate a kernel gain. Prototype executable:
`2d1ea438c2df923d7460876cbd59dc15e0f0dc523d6fd9e2c16b12e25d7a9bff`.

The existing `--reproducible` option keeps policy cost priors fixed.
It is a diagnostic here. All final width-three runs have 466 windows,
896 drafts and 606 accepted drafts, with the same window mix.

| Final fixed-policy metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Decode ms/window | 54.8891 | 54.3152 | 54.6341 | 55.2562 |
| Passes/s | 18.2186 | 18.4110 | 18.3036 | 18.0975 |
| Tokens/s | 41.9105 | 42.3533 | 42.1061 | 41.6320 |
| Prefill ms | 3280.0000 | 3281.0000 | 3279.0000 | 3274.0000 |

Mean window time falls from 55.07265 to 54.47465 ms; passes/s rise from
18.15805 to 18.35730. Baseline pair spread is 0.67%, candidate 0.59%.
Both candidate measurements are faster than both baseline measurements.
An independent prototype fixed-policy ABBA saves 0.95% per window.

| Final single-token metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Decode ms/window | 34.4993 | 34.5425 | 34.5576 | 34.4757 |
| Passes/s | 28.9861 | 28.9498 | 28.9372 | 29.0060 |
| Prefill ms | 3214.0000 | 3215.0000 | 3217.0000 | 3216.0000 |

Mean T1 window time rises from 34.48750 to 34.55005 ms, or 0.18%.
Baseline spread is 0.068%, candidate 0.044%. This observed cost is retained
in the tradeoff. Unlocked-clock effects are not isolated. The change
favors the current MTP workload; it is not a universal decode improvement.

Absolute timings shift between sessions. Only within-session paired
comparisons support the gain claims. No new 256K performance claim is
made for this kernel; the [full-context comparison](turing-256k-mtp.md)
uses the preceding runtime.

## Profile and quality

The external CUPTI collector selects 100 consecutive warm main-model
windows per executable under the same fixed policy. Both captures have
329 main graphs, matching selected launch counts and no dropped records.

| Milliseconds/window | Baseline | Candidate |
|---|---:|---:|
| Main verification | 49.409391 | 48.940724 |
| FFN gate/up, included above | 14.806340 | 14.534159 |
| FFN down, included above | 11.740345 | 11.718184 |
| Draft generation | 3.967341 | 3.965406 |
| Kernels outside graphs | 1.385521 | 1.386776 |
| Summed GPU time | 54.762253 | 54.292906 |
| Elapsed interval | 55.219908 | 54.742061 |

GPU time falls 0.86%; gate/up falls 1.84%. The unchanged vocabulary head
also moves by 0.75%, so the profile does not isolate all clock and layout
effects. FFN gate/up plus down still account for about 48% of GPU time.

Existing random and real-geometry tests retain frozen hashes, row-width
and relocation identity, graph replay, nonzero rows and cancellation
epilogues. The two real product shapes retain CPU-double maximum absolute
errors 0.00000166893 and 0.00000295788 against dequantized Q8 inputs;
SwiGLU references and extreme encodings also pass.

Twelve conversation, prose, structured and longer-prompt requests match
all 3072 frozen greedy IDs, reading the first `T` and every `BT` record.
The forced-three-row wikitext bridge has 510 rows and is byte-identical
to the frozen baseline, SHA-256
`ed90d73243eef48d9bf68f881329a9687c6639564df3383b40fff0ee649a9c1d`.
Mean KLD is 0.0178815 and top-1 agreement 93.1373% on that slice.
This is a bridge, not a new full quality suite.

Standalone compiler phases total 1.610 seconds on Linux CUDA 13.0.88.
Windows CUDA 12.8 compilation passes with warnings treated as errors
and totals 2.688 seconds. Windows runtime remains unverified.
Local logging, CUDA-include and whitespace checks pass.

The final queue records 343 two-second GPU samples, peaks at 55.97 C
and 34247 MiB, and reports 250 W throughout. No sample reports software
or hardware thermal slowdown. Busy clocks range from 1530 to 1620 MHz.

The measured executable is selected in the existing API. Its FP16 cache,
context 4096, one running request and width-three cap are unchanged;
Docker configuration, host settings and profile checksum match before
and after. The running process has the qualified checksum and width.
Raw completion retains all 32 checked tokens, chat retains 17, and the
33 streamed events concatenate to the same raw answer. Health reports
the model loaded. The preceding executable remains available for rollback.
Other applications are left alone.

## Remaining work

Owner agent: compare MTP on/off in the current revision at 256K before
choosing its short-answer default, then profile prompt work for total-time
gains. Wider-window FFN work remains the main short-context cost.
Owner TBD: matching chat-reference quality, long-context semantics,
concurrency, other packs and Windows runtime qualification.

## Evidence

Private `ffn-wide-*` records retain both prototypes, source copies,
normal build/link commands, raw ABBA results, greedy IDs, quality rows,
traces, telemetry and deployment checks. The shared off-machine archive
and all 280 manifest entries verify, SHA-256:
`34233593bbb97e65fefff6c4ff36b7d7474cc96d4afffcb23dd1c00b87c5f699`.
It excludes model payloads, executables and private service configuration.
After verification, temporary traces and retired compiled prototypes are
removed from the host, reclaiming about 369 MiB. The selected executable,
preceding rollback executable, normal build objects and compressed archive
remain. Only the API remains among this task's containers.

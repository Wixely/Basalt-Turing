# Turing compact prefill attention

Measured 2026-12-08. Review 2026-12-15. Owner: agent.

The compact FP16 layout reduces 256K prefix time by 12.97% and total
request time by 12.72% against the previous Sandstone build. Decode is
unchanged within the observed spread. Both use the same NVFP4 weights;
this is a Sandstone-before/after comparison. A new paired llama.cpp run
has not been performed for this candidate.

## Layout and provenance

The Turing FP16 prefill stage packs each query into thread registers once
and keeps two compact 32 x 256 FP16 K/V tiles in shared memory. An XOR
swizzle assigns adjacent rows to different banks while preserving the
16-byte copies. The MMA, softmax and PV operation order is unchanged.
The shared GQA interface retains pooled and far-cache addressing. A thin
global wrapper calls the device stage. Blackwell retains its original path.

Source commit: `6efdcde0`, based on `fee45742`.
Candidate SHA-256:
`9d2e3a68de1a02ee93313a5db26033f05e88aa0106d6e860f5894da96174e26e`.
Baseline SHA-256:
`66a283812558b8d3f3b4df80098d6d1135797cc842457333126f5e394f2dc44c`.
The candidate uses the normal CMake kernel target and normal link command,
with a separate output pathname. Its bytes remain frozen throughout testing.
The changed source, normalized to LF, has SHA-256
`fa47314a3bb1e3506456b63450cae99f05224bab7b4133c51229c0ca2a43bb41`.

Shared allocation falls from 59136 to 32768 bytes per block, allowing two
96-thread blocks per SM instead of one at the measured 255-register usage.
The isolated prototype reports an 80-byte frame; the integrated kernel
reports 168 bytes, versus 72 in the baseline. A frame size alone does not
measure spill traffic. The cause of the difference remains open.

The changed translation unit compiles alone in 7.210 seconds with the
normal Release flags and `nvcc --time`: NVVM 3.088 seconds and ptxas
2.353 seconds. This timed build does not replace the measured executable.

## Kernel parity and microbench

All 28 isolated cases match the frozen baseline bit for bit: capacities
32, 257 and 4096 with 1/2/7/8/16/17/31 rows; capacities 32768 and 262144
with 1/17/4096 rows; and a full 4096-row chunk at capacity 4096.
Candidate-versus-baseline maximum absolute and relative errors are zero.
Against the double reference, both have maximum absolute error
0.000387459552062 and relative error 0.0121980576149, with denominator
floor 0.01. Geometry is 24 query heads, four KV heads and head width 256.

Isolated prototype milliseconds per 4096-row call, ABBA order, at 250 W:

| Capacity | Baseline A1 | Prototype B1 | Prototype B2 | Baseline A2 |
|---|---:|---:|---:|---:|
| 4096 | 9.312688 | 6.325216 | 6.332416 | 9.301664 |
| 32768 | 138.311768 | 97.236099 | 96.647629 | 138.863327 |
| 262144 | 1213.281372 | 837.691406 | 833.760681 | 1191.183472 |

Each position averages two CUDA-event repetitions in one process. The
earlier idle API remains resident. Logical QK+PV rates are 32.60/32.56,
31.80/32.00 and 31.26/31.40 TFLOP/s for the prototype pairs respectively.
These count useful causal work and exclude softmax and padded work.
The 256K baseline pair has 1.84% spread relative to its mean. These are
prototype microbench results; the full engine gain is measured separately.

A separate ABBA microbench links the actual frozen production objects,
with one warm-up and four event-timed calls per fresh process. At capacity
262144 and 4096 rows, times are 1194.860107, 920.900085, 918.979858 and
1195.300903 ms. Candidate rates are 28.431/28.490 logical TFLOP/s at the
250 W configured limit, verified before and after the check. All four
complete output hashes are `8276722534b655e4`. The integrated kernel
saves 23.02%, less than the prototype's roughly 30% saving. The larger
frame motivates profiling; a causal explanation remains unverified.

The integrated regression adds a 4096-row prompt ending at capacity
32768. Its complete frozen baseline hash remains `559369ee83285287`;
the first and last rows match the double reference with maximum absolute
error 0.00000625036108 and relative error 0.000625036108 (floor 0.01).
Rows 0, 7, 8, 15 and 4095 also match their one-row calls exactly.
The existing long-decode hash remains `85c9f4867d13dd69`.
The retained baseline hash-capture run exits 1 because its placeholder
expects zero; the passing integrated regression asserts the captured hash.

Seven scoped GPU tests pass: window, FP8 head, NVFP4 SwiGLU, GDN,
attention, quantized-prompt rejection and NVFP4 blocks. The initial wider
CTest selection found 13 unrelated unbuilt targets; those were not run.
Blackwell baseline and candidate PTX, compiled from a common pathname,
are byte-identical. Blackwell runtime and Windows remain unverified.

## Full 256K request

One RTX 8000, 250 W limit, unlocked clocks, all dense weights on GPU,
FP16 K/V, context 262144, one running request and no prompt cache,
drafting or vision. There are no expert tiers. The earlier API is absent
during this comparison and restored afterward. These checks modify no
other services.
Both builds use the same NVFP4 pack from the
[existing comparison](turing-comparison.md#configuration-and-provenance).

Four fresh processes use baseline, candidate, candidate, baseline order.
Every request receives the same 261880 pretokenized input tokens and
generates 256 tokens. There is no warm-up; filesystem caches are retained.
The stage client and fixture are those of the
[256K comparison](turing-256k-comparison.md). Engine arguments are
`--spec 1 --max-context 262144 --kv fp16 --max-running 1 --prompt-cache 0`.

Seconds in ABBA order. Startup runs from engine spawn to readiness inside
the container and excludes container launch;
request timing begins afterward. Prefix excludes the final prompt token
and first selection; TTFT includes them.

| Stage | Baseline A1 | Candidate B1 | Candidate B2 | Baseline A2 |
|---|---:|---:|---:|---:|
| Startup | 15.221 | 15.242 | 23.896 | 15.137 |
| Prefix | 946.841 | 823.787 | 824.164 | 946.594 |
| Request to first token | 946.966 | 823.915 | 824.291 | 946.720 |
| Remaining 255 output tokens | 17.903 | 17.902 | 17.905 | 17.916 |
| Total request | 964.870 | 841.816 | 842.197 | 964.637 |

Mean prefix time falls from 946.718 to 823.976 seconds; mean TTFT from
946.843 to 824.103 seconds; mean request time from 964.753 to 842.007
seconds. Decode means are 17.910 and 17.904 seconds, or 70.235 and
70.210 ms per window. Prefix pair spread relative to each mean is 0.026%
for baseline and 0.046% for candidate. Coverage is limited to this
session's two processes per build.

Candidate B2 has a startup outlier. Its weight-loading log reports
23 seconds versus 13 seconds in B1; the underlying cause is unmeasured.
Mean startup is therefore 15.179 seconds for baseline and 19.569 for
candidate. Including startup, mean total time is 979.932 versus 861.576
seconds. The outlier remains in all averages.

All four requests have 261880 input tokens, 261879 prefix rows, zero
reuse, 256 generated tokens and 255 subsequent decode windows, without
truncation. Every generated token matches the earlier frozen baseline
sequence. This verifies behavior on the repeated-document timing fixture;
it does not establish semantic quality across 256K.

The full session has 1833 two-second GPU samples, peaks at 59.34 C and
33087 MiB, and reports a 250 W limit throughout. Candidate clocks briefly
fall to 1605/1590 MHz. A second monitor covers 1252 samples beginning
during B1, so it excludes A1 and early B1: 286 show software power limiting;
none show software or hardware thermal slowdown. Instantaneous power draw
can exceed the configured limit. Faster changes remain outside coverage.

## Standard benchmark

Four fresh `basalt-bench` processes run ABBA at 250 W with the same idle
API resident throughout. They use `--spec 1 --seed 42 -t conv -p 2048 -r 1`,
FP16 K/V, context 4096, one running request and prompt cache zero. The
existing fixture order is preserved. Seed 42 also fixes the prefill nonce.
This checks the conversation subset and short prefill; it is not the full
multi-fixture standard suite. Absolute times cannot be compared directly
with the session that removed the idle API.

| Metric | Baseline A1 | Candidate B1 | Candidate B2 | Baseline A2 |
|---|---:|---:|---:|---:|
| Decode ms/window | 34.5697 | 34.5640 | 34.5922 | 34.5772 |
| Decode passes/s | 28.9271 | 28.9318 | 28.9083 | 28.9208 |
| Prefill ms | 3232 | 3224 | 3222 | 3234 |

Each decode has 1072 tokens/windows and ends normally. Each prefill has
2110 actual input tokens, including the fixed template, and zero reuse.
Mean decode is 34.57345 versus 34.57810 ms/window, a 0.013% difference,
smaller than the candidate pair's 0.082% spread. No decode improvement is
claimed. Mean short prefill falls from 3233 to 3223 ms (0.31%). Weight
loading varies from 15 to 41 seconds across this session and is excluded
from these inference spans. It remains a separate startup concern.

## Evidence and remaining work

Private `prompt-compact-*` evidence contains the exact commands, frozen
baseline source, candidate patch and source, model/fixture hashes,
raw protocol and benchmark logs, parity results, build/resource records,
PTX comparison and telemetry. The off-machine archive
`prompt-compact-evidence.tar.xz` has SHA-256
`5fcb6be11d24ac96d54e49815fad829a99e627b4e8a3015e4274e6f40e578960`.
The archive checksum and all 171 input checksums verify. Private service
configuration, model payloads and executables are excluded.

The API selects the exact measured candidate. Its live engine executable
hash matches, full Docker configuration and host settings compare equal,
and a real chat completion answers 2 + 2 with `4`. The existing 4096-token
service context is preserved. The previous binary remains available for
rollback. No benchmark containers remain and no shared pruning is used.

Owner agent: profile the integrated candidate's remaining prefill cost
and investigate the resource difference from the prototype before the
next kernel change. Exact output identity preserves the baseline's
behavior on these fixtures; semantic quality at 256K, other models,
concurrency and Windows validation remain pending, owner TBD.

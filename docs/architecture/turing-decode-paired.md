# Turing paired decode accumulators

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

NVFP4 decode assigns two adjacent logical reduction lanes to each thread.
A group of 16 threads computes a row, loading each packed weight byte
and its scale once for both values. The two FP32 accumulators retain the
original FMA sequences. Their shuffled reductions reproduce the original
addition tree, with the even and odd sums combined in the final step.
The 4 KiB shared lookup remains. No new alignment, model representation
or workspace requirement is introduced. Other formats retain 32-thread rows.

Baseline: `4b2928cb7e560b125726a2114046b4d220462b5c`.
Candidate: `cedcd9b5de35e0c03c2d56166be0144fe96c3acf`.
Candidate kernel SHA-256:
`6b0128eda7f50b3d6e5041ff92c89a6edafe3a8b685cb7cbd5bea2b8f586bc2f`.

The existing geometry, epilogue, prefix and relocation fingerprint remains
`18244d968bc5f293`. All 4,096 encoded scale/code pairs retain fingerprint
`5a315e3288b889a5`. Maximum CPU-double errors remain 0.165530141 absolute
and 0.000856164384 relative; candidate and baseline outputs match bits.
All 17 tests pass in 36.30 s. Both production-session fixtures retain
exact CPU-reference logits, including active FFNs and captured decode.

The engine builds with warnings treated as errors. CUDA 13/GCC 13 kernel
compilation phases total 1.454 s. The NVFP4 kernel uses 61 registers and
4,096 shared bytes, with no stack or local memory.

## Engine check

The RTX 8000 runs at a 250 W limit with unlocked clocks. Dense weights
remain entirely in VRAM, without expert tiers. An idle API engine stays
resident throughout. Every measured engine starts in a fresh process,
with FP16 KV, context 4096, one running slot, drafting and vision off.
The pack, five prompt ids and 32-token command are the same as the
[real-model checks](turing-model.md).

| Run | Build | Prompt ms | Decode ms for 31 subsequent steps |
|---|---|---:|---:|
| A1 | Baseline | 721 | 2867 |
| B1 | Candidate | 734 | 2675 |
| B2 | Candidate | 713 | 2685 |
| A2 | Baseline | 755 | 2889 |

All four token streams match. Mean decode time falls from 2,878 to
2,680 ms, a 6.9% reduction on this short request.

The short counting fixture from [shared lookup checks](turing-decode-shared.md)
runs through `basalt-bench` in fresh processes, with the same seed, cache,
context, placement and unchanged benchmark handling. Every case stops at
21 single-token windows; this is not the standard long fixture.

| Run | Build | ms/window | Passes/s |
|---|---|---:|---:|
| A1 | Baseline | 88.748 | 11.2679 |
| B1 | Candidate | 82.991 | 12.0496 |
| B2 | Candidate | 83.043 | 12.0420 |
| A2 | Baseline | 89.538 | 11.1684 |

Mean window time falls by 6.9%. Two-second telemetry samples peak at
79.31 C and show no active software thermal slowdown during the engine
runs. Shorter intervals are outside that sampling coverage.

## Matrix profile

The existing CUDA-event fixture retains its warm-up, two rotated weight
sets and eight timed calls. It now also profiles the production SwiGLU
gate/up pair, including its BF16 activation output, and the down product's
BF16 residual addition. SwiGLU bandwidth counts both matrices.

| NVFP4 shape and epilogue | A1 us | B1 us | B2 us | A2 us |
|---|---:|---:|---:|---:|
| 17408 x 5120 Store | 335.656 | 307.176 | 327.972 | 335.872 |
| 5120 x 17408 Store | 347.400 | 338.944 | 353.528 | 348.124 |
| 17408 x 5120 SwiGLU | 613.188 | 593.632 | 622.592 | 634.852 |
| 5120 x 17408 AddBf16 | 336.444 | 339.156 | 353.476 | 349.012 |

Candidate mean logical bandwidth is about 158, 145, 165 and 145 GB/s,
respectively. These component results include regressions and variation;
they do not independently establish the full-engine gain or isolate its
cause. The frozen parity checks also pass after the benchmark extension.

Exploratory matrix timings vary substantially. A cleanup of the paired
prototype retains identical normalized PTX but initially loses some of
its apparent gain; repeated runs vary again. Clock or runtime effects are
suspected but not isolated. Early standalone timings do not establish
the gain; the matched complete-engine measurements support this change.
Four- and eight-accumulator variants preserve output bits but run slower.
Packed-word and grouped-scale trials also fail to improve both large shapes.

These short checks do not qualify sustained throughput or full model
quality. Installed Qwen remains faster. Next actions: owner agent,
continue matrix optimization and quality validation; owner user, check
cooling and airflow before sustained qualification. Raw source, hashes,
commands, build logs and measurements are retained outside the repository.

The paired candidate passes model discovery, chat and completion smoke
checks. The subsequent [FP8 shared lookup](turing-decode-fp8.md) retains
this NVFP4 path and adds full head and encoding validation.

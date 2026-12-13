# Turing shared NVFP4 lookup

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

The subsequent [paired-accumulator change](turing-decode-paired.md)
retains this table and reduces repeated weight and scale loads.

NVFP4 decode stages a 4 KiB magnitude table in shared memory once per
block. Sign bits are applied after lookup. This replaces the previous
16 KiB global table while preserving the accumulation order and epilogues.
Initialization and its barrier precede the stage's early return. The
other formats and Blackwell path retain their implementations.

Baseline: `caee2f19`, with the kernel from `bda5c44d`.
Candidate: `14ae04343088a5d947aa202025ea530de7afb930`.
Candidate kernel SHA-256:
`bf4bf5b5da3278081d7095440705986b94dd72335b1d8ada784b3d714501b82e`.

Both frozen fingerprints remain unchanged: `18244d968bc5f293` for the
geometry, epilogue, prefix and relocation checks; `5a315e3288b889a5` for
all 4,096 encoded scale/code pairs. Maximum CPU-double errors remain
0.165530141 absolute and 0.000856164384 relative; baseline/candidate
outputs match bits. All 17 tests pass in 36.16 s. Both native session
tests retain exact CPU logits, including active FFNs and graph replay.

The engine builds with warnings treated as errors. CUDA 13/GCC 13 compiler
phases total 1.434 s for the candidate kernel. Its NVFP4 product uses 56
registers and 4,096 shared bytes, with no stack or local memory.

## Short measurements

All runs use the RTX 8000 at 250 W, unlocked clocks, an idle API engine
resident on the GPU, FP16 cache, context 4096 and one running slot. Dense
weights remain entirely in VRAM, without expert tiers.

The matrix fixture retains its warm-up, two rotated weight copies and
eight CUDA-event repetitions, excluding activation packing.

| NVFP4 shape | A1 us | B1 us | B2 us | A2 us |
|---|---:|---:|---:|---:|
| 17408 x 5120 | 413.168 | 335.044 | 335.084 | 399.872 |
| 5120 x 17408 | 448.116 | 347.896 | 348.004 | 460.520 |

Mean call time falls by 17.6% and 23.4%, with about 150 and 144 logical
GB/s of weights. Other formats remain close to baseline.

The direct-engine ABBA uses fresh processes, the same native pack, five
input ids and 32-token command from [real-model checks](turing-model.md).

| Run | Build | Prompt ms | Decode ms for 31 subsequent steps |
|---|---|---:|---:|
| A1 | Baseline | 740 | 3344 |
| B1 | Candidate | 739 | 2881 |
| B2 | Candidate | 749 | 2890 |
| A2 | Baseline | 757 | 3381 |

All four token streams match. Mean decode time falls from 3,362.5 to
2,885.5 ms, a 14.2% reduction on this short request.

An additional `basalt-bench -t conv --seed 42 --spec 1` ABBA uses a
temporary custom fixture: "Print only the integers from 1 through 10 on
one line, separated by spaces." The native API tokenizer encodes its
chat markup with thinking closed. Every fresh process stops after 21
single-token windows. This fixture avoids the long conversation's thermal
limit and is not the standard conversation benchmark. Its warm-up and
request handling are unchanged. Context, cache and placement match above.

| Run | Build | ms/window | Passes/s |
|---|---|---:|---:|
| A1 | Baseline | 104.590 | 9.5611 |
| B1 | Candidate | 89.905 | 11.1229 |
| B2 | Candidate | 90.100 | 11.0988 |
| A2 | Baseline | 104.914 | 9.5316 |

Mean window time falls by 14.1%. Two-second telemetry samples report no
active software thermal slowdown during either engine ABBA run, with a
sampled peak of 82.25 C. The samples cannot exclude shorter intervals.
The deployed candidate passes model discovery and the chat smoke check.

These short checks do not qualify sustained throughput. The previously
observed [thermal limit](turing-decode-table.md#sustained-run-limit) and
the gap to installed Qwen remain. Next: owner agent, continue decode
optimization and full quality checks; owner user, check cooling and
airflow before sustained qualification. Raw source, hashes, commands,
build logs and ABBA evidence are retained outside the repository.

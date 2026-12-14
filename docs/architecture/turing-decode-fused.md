# Turing gate/up decode loop

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

The NVFP4 SwiGLU product computes gate and up together in one reduction
loop. Both products share activation loads and index calculations while
keeping separate FP32 accumulators. Each retains the preceding FMA
sequence and reduction tree. The final per-matrix scale and SwiGLU
expression are unchanged. Single-matrix products use the same helper
with one accumulator pair. FP8 and other formats retain their path.
Blackwell source selection is unchanged.

This targets the gate/up product identified in the
[inference profile](turing-profile.md). It adds no model representation,
workspace, alignment requirement or user option.

Baseline: `bd51a0b0`, with the runtime implementation from
`e50a10d33ea4ba83fb6dab954976c171aa1f1059`.
Candidate kernel SHA-256:
`6c8db29d5533992a8da852464698264fbe901c1ef18cae3cd020a6893ea3e1df`.
Selected implementation: `998d3ab576899e4382c7be148c09c9487e49204e`.

## Parity

The new `turing_window_parity --nv4-fused` case exercises the full
17408 by 5120 gate/up pair with independent random weights and scales.
It checks padded FP32 output, BF16 activation output, untouched suffixes,
widths 1, 4, 16 and 65, and relocation of the same token to each window's
last position. Sampled CPU-double products feed the reference SwiGLU.

The baseline freezes fingerprint `49f2460f4b42f355`; the candidate
matches it. Both have maximum CPU-reference errors of 8.18140539e-5
absolute and 0.000392314194 relative, within the combined tolerance.
Candidate versus baseline error is zero in these frozen outputs.
The existing geometry, NVFP4 encoding, FP8 encoding and full-head
fingerprints also remain unchanged.

All 19 component tests pass in 39.90 s. Both production-session fixtures
retain exact CPU logits, including active FFNs and captured decode.
Engine and component builds pass with warnings treated as errors.
The NVFP4 kernel uses 64 registers, 4096 shared bytes and no stack or
local memory. CUDA 13/GCC 13 compilation phases total 1.455 s.

## Matrix measurements

The RTX 8000 runs at its unchanged 250 W limit with unlocked clocks.
The CUDA-event fixture retains one warm-up, two rotated weight sets
and eight timed calls. Times below are microseconds for one activation
row. The SwiGLU bandwidth counts both matrices.

| NVFP4 shape and epilogue | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 17408 x 5120 Store | 326.824 | 318.040 | 318.168 | 319.408 |
| 5120 x 17408 Store | 353.792 | 364.288 | 363.432 | 360.168 |
| 17408 x 5120 SwiGLU | 622.308 | 552.708 | 552.492 | 622.216 |
| 5120 x 17408 AddBf16 | 354.292 | 355.108 | 353.480 | 354.068 |

Mean SwiGLU time falls by 11.2%, with about 181 GB/s of logical weights.
The down Store case regresses; the production residual-add case stays
close to baseline. Complete-engine checks determine whether to select
the change.

## Engine measurements

Each fresh process uses the verified native pack and five prompt ids
from the [real-model check](turing-model.md), generating 32 tokens with
FP16 KV, context 4096, one running request and no drafting or vision.
All dense weights stay in VRAM, without expert tiers. The same idle API
engine remains resident throughout the comparisons.

| Run | Build | Prompt ms | Decode ms for 31 subsequent steps |
|---|---|---:|---:|
| A1 | Baseline | 714 | 2641 |
| B1 | Candidate | 717 | 2573 |
| B2 | Candidate | 716 | 2580 |
| A2 | Baseline | 743 | 2663 |

All four token streams match. Mean decode time falls from 2652 to
2576.5 ms, a 2.8% reduction on this short request.

The short custom counting fixture from
[shared lookup checks](turing-decode-shared.md) runs through
`basalt-bench -t conv --seed 42 --spec 1`, with unchanged warm-up and
request handling. Every case stops at 21 single-token windows.

| Run | Build | ms/window | Passes/s |
|---|---|---:|---:|
| A1 | Baseline | 82.2000 | 12.1655 |
| B1 | Candidate | 79.7190 | 12.5441 |
| B2 | Candidate | 79.7952 | 12.5321 |
| A2 | Baseline | 82.7095 | 12.0905 |

Mean window time falls from 82.45475 to 79.7571 ms, about 3.3%.
Two-second samples peak at 80.72 C without recorded software thermal
slowdown during these comparisons. Shorter intervals are outside that
sampling coverage. This is a short custom fixture; sustained throughput
and the standard long benchmark remain unqualified.

A subsequent CUPTI diagnostic records 31.528 ms/token in gate/up and
20.943 ms/token in down, across 30 captured replays of 612 kernels each.
It preserves the generated tokens and reports no dropped records. Its
sampled peak is 81.12 C without recorded thermal slowdown. The component
gain is smaller than the random-weight microbenchmark suggests; input
distribution, clocks and cache effects are not isolated. This diagnostic
is outside the matched ABBA comparison and does not establish a separate
performance gain against the earlier profile.

## Unsigned offset follow-up

Baseline: `04d3c8bd`. The follow-up uses an unsigned 64-bit offset for
the nonnegative weight index before division by two. It removes ten
signed shifts from the NVFP4 kernel's emitted PTX without changing
product arithmetic. Candidate kernel SHA-256:
`7ec350443926b70047c9858e32a3d1e873aab86346caccd4e5910288d8428f86`.

All 19 component tests pass in 39.20 s with the same frozen fingerprints.
Both production-session fixtures retain exact CPU logits. Engine and
component builds pass with warnings treated as errors. Resource use
remains 64 registers and 4096 shared bytes, without stack or local memory;
CUDA 13/GCC 13 compilation phases total 1.412 s.

The same 250 W limit, unlocked clocks, all-VRAM dense weights, idle API
residency, fresh processes, pack and requests apply. Direct ABBA produces
identical token streams:

| Run | Build | Prompt ms | Decode ms for 31 subsequent steps |
|---|---|---:|---:|
| A1 | Baseline | 732 | 2576 |
| B1 | Candidate | 728 | 2564 |
| B2 | Candidate | 716 | 2571 |
| A2 | Baseline | 722 | 2593 |

Mean decode time falls from 2584.5 to 2567.5 ms, about 0.7%.
The unchanged short counting fixture gives:

| Run | Build | ms/window | Passes/s |
|---|---|---:|---:|
| A1 | Baseline | 79.7810 | 12.5343 |
| B1 | Candidate | 79.4476 | 12.5869 |
| B2 | Candidate | 79.5238 | 12.5749 |
| A2 | Baseline | 80.2571 | 12.4600 |

Mean window time falls from 80.01905 to 79.4857 ms, also about 0.7%.
This is a small gain. Two-second samples peak at 81.25 C without
recorded software thermal slowdown; gaps between samples are unqualified.

| NVFP4 shape and epilogue | A1 us | B1 us | B2 us | A2 us |
|---|---:|---:|---:|---:|
| 17408 x 5120 Store | 316.900 | 320.764 | 316.800 | 319.440 |
| 5120 x 17408 Store | 364.192 | 362.496 | 362.028 | 351.744 |
| 17408 x 5120 SwiGLU | 551.308 | 551.928 | 552.108 | 532.036 |
| 5120 x 17408 AddBf16 | 352.948 | 350.108 | 356.576 | 340.528 |

The CUDA-event fixture retains its warm-up, two rotated weight sets and
eight timed calls. Candidate logical bandwidth is about 157, 138, 182
and 142 GB/s, respectively. These matrix results include regressions and
variation; the full-engine comparisons establish the small measured gain.

Rejected scratch trials include two- and four-copy lookup tables,
explicit row-pointer hoisting, larger unroll factors, separate compiled
epilogues and explicit launch bounds. They retain the tested output bits
but fail to improve the measured production shapes overall. Sources and
raw results remain outside the repository. The
[NVFP4 MMQ probe](turing-mmq.md) is the next larger candidate to investigate.

## Remaining work

The deployed candidate passes model discovery, completion and chat checks.
Its running executable matches the tested candidate's SHA-256. Temporary
containers are removed; the API is the only retained task container.
The unsigned-offset follow-up is selected in
`e9e24e714ca4c797541c4d3fcb4c7421d983553d` and passes those API checks too.
The faster MMQ probe remains outside the selected engine path.

The installed llama.cpp engine remains faster. Owner agent: continue
optimizing NVFP4 products, including the down projection, while preserving
frozen output parity and checking complete-engine ABBA. Extend full
BF16-reference quality coverage. Owner user: check cooling and airflow
before sustained qualification. Raw source, hashes, commands, build logs,
ABBA measurements and the diagnostic trace are retained outside the
repository.

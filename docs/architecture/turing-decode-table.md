# Turing NVFP4 lookup

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

The subsequent [shared-table change](turing-decode-shared.md) replaces
this initial global-table implementation and preserves its outputs.

The NVFP4 decode product uses a 16 KiB immutable device table of scaled
E2M1 values. The compiler constructs its 256 scale-byte by 16 code entries;
no initialization kernel, model copy or user setting is required. Scale
plane indexing uses unsigned division for nonnegative matrix coordinates.
The existing accumulation order, warp reduction and epilogues remain.
Other formats and the Blackwell implementation retain their existing code.

## Parity and build

Baseline: `0238c38d31fbba556d8898453c35a922faf3f9ae`.
Candidate: `bda5c44da97e6a448d8d80dcb29f9afb733923bc`.
The candidate kernel has SHA-256
`1e602954ad6b171b44505b561afcdf2f54ff1499946c7466a1c1591c81f7d2fa`.

Both builds pass the existing full-geometry, prefix, relocation and
epilogue checks with frozen output fingerprint `18244d968bc5f293`.
Maximum errors against the CPU double reference remain 0.165530141
absolute and 0.000856164384 relative. Candidate and baseline match bits.

An additional one-hot activation check exercises all 4,096 scale/code
pairs, including signed scales, zeros, subnormals and NaNs. Every finite
output matches the CPU dequantizer exactly; invalid scales produce NaN.
Both builds produce the separately frozen fingerprint `5a315e3288b889a5`.

The native engine builds with warnings treated as errors. All 17 component
tests pass in 36.40 seconds. Both synthetic native sessions retain exact
CPU-reference logits, including the active FFN and graph-replay case.
CUDA 13.0/GCC 13 compilation phases for the changed kernel total 1.499 s.
Its NVFP4 kernel uses 58 registers and no stack, local or shared memory.

## Short measurements

These ABBA runs use one RTX 8000 at 250 W, unlocked clocks, an idle API
engine resident on the same GPU, and all dense weights in VRAM. There are
no expert tiers. The matrix fixture rotates two weight copies and times
eight calls with CUDA events after one warm-up, excluding activation packing.

| Format and matrix rows x columns | A1 us | B1 us | B2 us | A2 us |
|---|---:|---:|---:|---:|
| NVFP4 17408 x 5120 | 485.864 | 414.412 | 414.408 | 467.532 |
| NVFP4 5120 x 17408 | 499.968 | 445.544 | 445.204 | 519.680 |
| FP8 17408 x 5120 | 369.176 | 369.464 | 369.832 | 368.612 |
| FP8 5120 x 17408 | 431.616 | 430.852 | 429.828 | 431.188 |
| BF16 17408 x 5120 | 363.536 | 363.520 | 363.264 | 363.696 |
| Q8 planes 17408 x 5120 | 379.984 | 380.672 | 380.416 | 380.160 |

Mean NVFP4 times fall by 13.1% and 12.6%, moving about 121 and 113
logical GB/s of weights. Other formats remain close to baseline.
An exploratory standalone binary measured 328/383 us at these shapes;
its normalized PTX matches the final binary's PTX. Runtime/cache or clock
sensitivity is suspected but not isolated. The final-build ABBA results
above support the comparison; the faster exploratory timings are not a
production performance claim.

The direct-engine run uses the pack, five prompt ids and 32-token command
from [real-model checks](turing-model.md). Every run starts a fresh process.
The recorded temperatures before its runs range from 65.00 to 73.66 C.

| Run order | Build | Prompt ms | Decode ms for 31 subsequent steps |
|---|---|---:|---:|
| A1 | Baseline | 757 | 3870 |
| B1 | Candidate | 741 | 3349 |
| B2 | Candidate | 753 | 3367 |
| A2 | Baseline | 770 | 3928 |

All four token streams match. Mean decode time falls from 3,899 to
3,358 ms, a 13.9% reduction on this short request. The installed GGUF
engine remains faster; this is a comparison with the previous Sandstone
build, with no claim about sustained throughput.

## Sustained-run limit

The paired `basalt-bench` wikitext probe uses one reference chunk, T=1,
the existing prefix reference from [real-model checks](turing-model.md),
FP16 KV, context 4096 and one slot. The API is unloaded for these probes.
Baseline and candidate produce identical 255-row quality files: mean KLD
0.0194057, top-1 agreement 92.549%, PPL 4.32911 and reference PPL 4.29452.
This checks unchanged outputs on one chunk; it adds no reference coverage
beyond the earlier two-chunk smoke run.

| Probe | Decode ms | ms per single-token window | Passes/s |
|---|---:|---:|---:|
| Baseline | 37998.1 | 149.01 | 6.71 |
| Candidate | 30906.3 | 121.20 | 8.25 |

Both probes begin below 65 C but reach active software thermal slowdown
during decoding. These timings are diagnostic and do not establish a
speedup. The planned second half of this ABBA probe is cancelled.

The standard 1,200-token conversation fixture was stopped during its
first baseline run. The GPU reached about 82 C and reported active
software thermal slowdown, with observed SM clocks of 300 to 570 MHz.
The configured power limit remained 250 W. The incomplete run supplies
no performance result. Its diagnostics and partial logs are retained.

Next actions: owner user, check cooling and chassis airflow before
sustained qualification; owner agent, complete matched benchmark and
quality runs after cooling permits them, then continue decode optimization.
Full model quality validation and the target of beating installed Qwen
remain open. Raw logs, source and binary digests are retained outside
the repository. Temporary test containers remove themselves on exit.

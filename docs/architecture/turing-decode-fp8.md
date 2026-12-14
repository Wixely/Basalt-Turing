# Turing FP8 decode lookup

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

The FP8 window product stages all 256 E4M3 values in 1 KiB of shared
memory per block. The existing NVFP4 table supplies each magnitude through
its unit-valued code; the encoded sign is then applied. The product keeps
its FMA sequence, reduction tree, row scaling and epilogues. NVFP4 retains
the paired implementation, and Blackwell source selection is unchanged.
No model expansion or global workspace is added.

Baseline: `28c9619f`, with kernel SHA-256
`6b0128eda7f50b3d6e5041ff92c89a6edafe3a8b685cb7cbd5bea2b8f586bc2f`.
Candidate kernel SHA-256:
`50694349f70a16ba48ffe40b9778e671e531375ec2c3e54c9b572e2ea1ec47e3`.
Selected implementation: `e50a10d33ea4ba83fb6dab954976c171aa1f1059`.

## Parity

`turing_window_parity --f8` checks every encoded FP8 value, including
NaNs, against the CPU conversion. It also checks the actual 248320 by
5120 head geometry against sampled double-precision dot products, with
padded strides, row scales, window widths 1 and 4, and token relocation.
The baseline freezes these additional fingerprints:

| Check | Output fingerprint |
|---|---|
| All 256 encodings | `90d24e2fdaa88bcd` |
| Full vocabulary head | `2736e70bbd159987` |

The candidate matches both fingerprints. Maximum head error against the
CPU double reference is 0.000354766846 absolute and 4.36899578e-6 relative.
The existing geometry fingerprint `18244d968bc5f293` and NVFP4 encoding
fingerprint `5a315e3288b889a5` also remain unchanged. Candidate versus
baseline error is zero in these frozen outputs.

All 18 component tests pass in 38.75 s. Both production-session fixtures,
including active FFNs and captured decode, retain exact CPU logits.
The engine and component builds pass with warnings treated as errors.
CUDA 13/GCC 13 compilation phases for the product total 1.435 s. Its FP8
kernel uses 55 registers, 1024 shared bytes and no stack or local memory.

## Measurements

All runs use the RTX 8000 at its unchanged 250 W limit, with unlocked
clocks. The CUDA-event fixture warms once, rotates two weight sets and
times eight calls. Times below are microseconds for one activation row.

| FP8 rows x columns | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 17408 x 5120 | 327.456 | 266.496 | 266.512 | 325.492 |
| 5120 x 17408 | 378.112 | 265.140 | 266.240 | 377.716 |
| 248320 x 5120 | 4514.304 | 3704.320 | 3705.588 | 4516.072 |

Candidate logical weight bandwidth is approximately 334, 335 and 343 GB/s,
respectively. These matrix gains do not predict the full-engine gain.

Fresh engine processes use the verified native pack and five prompt ids
from the [real-model check](turing-model.md), generating 32 tokens with
FP16 KV, context 4096, one running request and no drafting or vision.
Dense weights stay entirely in VRAM; there are no expert tiers. The same
idle API engine remains resident during all measurements.

| Run | Build | Prompt ms | Decode ms for 31 subsequent steps |
|---|---|---:|---:|
| A1 | Baseline | 722 | 2671 |
| B1 | Candidate | 724 | 2649 |
| B2 | Candidate | 714 | 2652 |
| A2 | Baseline | 733 | 2696 |

All four token streams match. Mean decode time falls from 2683.5 to
2650.5 ms, a 1.2% reduction on this short request.

The custom counting fixture from [shared lookup checks](turing-decode-shared.md)
runs through `basalt-bench -t conv --seed 42 --spec 1`, retaining its
warm-up and request handling. Every case stops at 21 single-token windows.
This is a short custom fixture; the standard long fixture remains pending.

| Run | Build | ms/window | Passes/s |
|---|---|---:|---:|
| A1 | Baseline | 82.9286 | 12.0586 |
| B1 | Candidate | 82.2619 | 12.1563 |
| B2 | Candidate | 82.8048 | 12.0766 |
| A2 | Baseline | 83.6429 | 11.9556 |

Mean window time falls from 83.28575 to 82.53335 ms, about 0.9%. This is
a small gain with visible run-to-run variation. Two-second telemetry
samples peak at 80.34 C with no active software thermal slowdown recorded;
shorter intervals are outside that sampling coverage.

## Remaining work

The deployed build passes model discovery, completion and chat checks.
Its running executable matches the tested candidate's SHA-256. Temporary
containers are removed; the API is the only retained task container.

The installed llama.cpp engine remains faster. These checks do not qualify sustained
throughput or full model quality. Owner agent: profile NVFP4 gate/up and
down products against available memory bandwidth, then test the next
change with frozen parity and engine ABBA. Extend BF16-reference quality
coverage. Owner user: check cooling and airflow before sustained
qualification. Raw source, hashes, commands, build logs and measurements
are retained outside the repository. The subsequent
[inference profile](turing-profile.md) ranks the remaining decode costs.

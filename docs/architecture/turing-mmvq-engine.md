# Turing NVFP4 vector experiment

Status: 2026-12-07. Review: 2026-12-14. Owner: agent.

This scratch engine keeps the [MMQ experiment's](turing-mmq-engine.md)
in-place weight preparation and prompt path. Decode uses the existing
`quantize_q8_1_rows` and `iq_mmvq` interfaces for NVFP4 block matrices.
Activations have FP16 Q8 scales, unlike MMQ's FP32 activation scales.
The selected backend and deployed API remain unchanged.

The source baseline is `4cb8b7550e0610259771ee8a65568c4bf172486f`.
MMQ baseline binary SHA-256:
`a6f6962b8a7ce97c2d8a449309bc3849b8f85065521322a6c7677aefd102b9b7`.
MMVQ candidate binary SHA-256:
`1390d751f6bb3125d043425f1a65800d2ec25b0f479d6c77f7f1b9a078083bb7`.
The candidate source and build commands are retained with the evidence.

## Checks and measurements

The matrix probe uses 17408x5120 and 5120x17408 weights, nine activation
rows and six sampled weight rows. Double-precision CPU products use both
the original inputs and the actual packed activation codes.

| Matrix | Packed max absolute error | Packed max relative error | Packed relative RMS |
|---|---:|---:|---:|
| 17408x5120 | 1.62e-6 | 7.92e-7 | 6.84e-8 |
| 5120x17408 | 4.57e-6 | 3.98e-6 | 1.21e-7 |

Against original FP32 inputs, relative RMS is 0.00392 and 0.00470,
including activation quantization. Prefix widths 1, 2, 4 and 8 against
9, token relocation and graph replay preserve output bits. Zero-input
rows remain zero. Uploads synchronize before non-default-stream consumers.

At a 250 W limit with unlocked clocks, ten warmed single-row calls take
127.386 and 142.115 us, excluding activation packing. These diagnostic
matrix timings are not matched ABBA comparisons.

The complete-engine comparison uses the same pack, short counting fixture,
seed 42, FP16 KV, context 4096 and one running request, without drafting.
All dense weights remain on one GPU, with no expert tiers and the same
idle API engine resident. Each run starts a fresh process after cooling
below 77 C. Fixture warm-up and request order remain unchanged.

| ABBA order | Build | ms/window | passes/s |
|---|---|---:|---:|
| A1 | MMQ | 53.9429 | 18.5381 |
| B1 | MMVQ | 41.7333 | 23.9617 |
| B2 | MMVQ | 41.7476 | 23.9535 |
| A2 | MMQ | 53.9429 | 18.5381 |

Mean window time falls 22.6%. Two-second samples peak at 79.66 C during
the comparison, without sampled thermal slowdown. The telemetry file also
contains later trace and quality runs; their timestamps separate them.
An earlier comparison whose last control reaches thermal slowdown is
excluded. These short results do not establish sustained throughput or a
win over llama.cpp.

## Remaining costs

A separate CUPTI diagnostic records 30 graph replays with 1,284 kernels
each. Mean GPU kernel time is 43.777 ms/step and wall span is 44.457
ms/step. The analyzer checks projection counts and reports no missing
records. The vocabulary head remains on the FP8 window product.

| Component | ms/step | GPU kernel time |
|---|---:|---:|
| FFN gate/up | 15.872 | 36.3% |
| FFN down | 8.786 | 20.1% |
| GDN QKV, Z and output projections | 8.723 | 19.9% |
| FP8 vocabulary head | 3.447 | 7.9% |
| Attention Q/K/V and output projections | 2.657 | 6.1% |
| GDN recurrence and output norm | 1.642 | 3.8% |

RMS normalization takes 0.979 ms and Q8 activation packing 0.524 ms.
Projection arithmetic remains the main cost. Extra scale, residual and
SwiGLU launches together take about 0.683 ms. This profile is diagnostic,
not an ABBA comparison with the earlier selected-backend profile.

## Quality and evidence

The same two-chunk, 510-row BF16-reference check gives mean KLD 0.0180606,
top-1 agreement 92.9412% and PPL 6.07314. The selected engine gives
0.0201863, 93.1373% and 6.03000; BF16 reference PPL is 6.04681.
The one-row top-1 reduction needs a larger paired check. These results do
not qualify a changed default. The longer quality run reaches thermal
slowdown; its timings are excluded from performance claims.

The retained `mmvq-engine-evidence.tar.xz` has SHA-256
`e0c0a582b0cc1d078c0be886185fba7e648d1285bb7fe8d21659ba1c564d9367`.
It includes source, patch, build and run commands, raw ABBA results,
temperature samples, matrix checks, the CUPTI collector and analyzer,
raw trace and quality rows. The model and reference provenance are in the
linked MMQ experiment's evidence bundle.

Owner agent: test a smaller NVFP4 lookup in the vector product, then
compare the promising engine with llama.cpp in a fresh session. Run full
paired wikitext coverage and obtain the matching chat reference before
selecting a numerically different backend. Owner user: check cooling and
airflow before sustained performance validation.

The [lookup and fusion experiments](turing-vector-fusions.md) extend this
path and include a fresh same-prompt comparison with llama.cpp.

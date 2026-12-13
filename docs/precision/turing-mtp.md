# Turing two-token MTP

Measured 2026-12-08; review 2026-12-15. Owner: agent.

Qwen3.8-27B supports `--spec 2` with its packed MTP head and an FP16
cache on the RTX 8000. Standard conversational decode improves from
28.95 to 40.05 tokens/s, with identical checked greedy output. The
[wider-window follow-up](../architecture/turing-wide-mtp.md) adds widths
three and four and shares FP8 head weights. INT8 MTP, widths above four,
DFlash and vision remain rejected. This page records the two-token baseline.

## Implementation and provenance

The model adapter selects its existing MTP path. Shared serving code is
unchanged. Two-row NVFP4 matrix products share weight loads within each
CTA while preserving each row's original reduction. SwiGLU follows the
same operation order. The residual epilogue explicitly rounds the scaled
product before addition; contracting this into an FMA changes output.
Blackwell retains its existing implementation behind the compile guard.

The source starts at `9033c730` plus the
[INT8 workspace change](turing-int8-cache.md), committed as `fd36d8c0`.
The qualified prototype
executable SHA-256 is
`91a3eb8f040cd490224caa47fc61258ef926132dc7a3588120e232ed66ce3346`;
its frozen CUDA source SHA-256 is
`1b24137e44c2aad6d7dcde098fedf8c5683e273233b4edeb5327b5f0670b86b1`.
The normal integrated executable SHA-256 is
`0dbbde850d3c1eb5889c8d0a7885be4653a2eda0a88b32a4645233c29577e0b9`.
Runtime source is committed as `f3177f57`.
Its changed runtime sources, normalized to LF, have SHA-256:

| Source | SHA-256 |
|---|---|
| `src/dense/model.cpp` | `05cbc6c47483669bae70adaace121ea15c300b2b25b54c067a73a1bbd958714a` |
| `src/kernels/cuda/turing/nvfp4_blocks.cu` | `9cae5c9e045c350ebf79290dcc9e471f1565724b71abc1de2d59f13c970487d1` |
| `src/models/qwen35/adapter.cpp` | `e40b1c8410ae492639ac9f87ec718ed1929e61a0a777110d363c42eec7de90ad` |

Model and BF16 reference checksums are pinned in the INT8 report. All
performance measurements use Linux, CUDA 13.0.88, one RTX 8000 at 250 W,
GPU-resident matrices, host embeddings and no peer or offload tier.
MTP increases GPU matrix storage from 15014078016 to 15465397824 bytes.

## Parity and quality

Forty-eight random raw-output cases match the frozen original production
kernel exactly: four geometries, four operations and three scales,
including two nonzero rows and the 248320 x 5120 output geometry.
The cancellation regression with exact products 3 and 6 detects the
rejected FMA implementation; both the actual original and selected
implementation pass. Rows retain their hashes across window widths.

CPU-double references cover dequantized products and whole SwiGLU.
For five SwiGLU geometries, maximum absolute errors are 0.00000708029,
0.0000256848, 0.000617209, 0.0000000147272 and 0.000000379247.
Corresponding relative RMS errors are 1.19584e-7, 1.50941e-7,
8.54443e-8, 7.37206e-8 and 1.40796e-7. The largest absolute error
uses extreme byte patterns. Maximum relative error with a 1e-6 floor
is 2.03075e-5. Tests compare against the original frozen hashes as well
as the mathematical reference.
For the two large model product geometries, dequantized-Q8 CPU-double
maximum absolute errors are 0.00000166893 and 0.00000295788; maximum
relative errors are 9.78117e-7 and 7.84239e-6. Corresponding relative
RMS errors are 7.25384e-8 and 9.68892e-8. These exclude input
quantization error; the raw-output comparison to the frozen original
has zero error.

Greedy `--spec 1` versus `--spec 2` matches all 256 tokens for each of
conv, struct, prose and long. Spec-1 output also matches the frozen
pre-MTP engine. The full forced-two-row wikitext gate covers all 100
chunks and 25,500 rows. Every stored row is byte-identical to FP16 T1;
both row files have SHA-256
`42f168042ed698779c7fffa2c2bd23fdcfcee8678f972e51b1b743b6c3993553`.
Mean KLD is 0.0227748436, top-1 93.34117647%, PPL/BF16 1.012827519,
with the same intervals reported for FP16 in the INT8 report. Paired
KLD and top-1 differences are zero with intervals [0, 0]; PPL ratio
is one with interval [1, 1].

The command is the INT8 report's full-gate command with `--spec 2`,
`--kld-t 2`, `--kv fp16` and the qualified prototype engine. This gate
measures available wikitext, not the matching chat suite or 256K semantics.
The normal integration passes five scoped GPU tests, all four greedy
fixtures, invalid-setting checks and three 510-row quality bridges:
FP16 T1, FP16 T2 and INT8 T1. The updated CPU reference test also passes
on the target after a normal CMake rebuild. Windows CUDA compilation
passes; Windows runtime qualification remains pending, owner TBD.

## Kernel and engine ABBA

Microbench microseconds, original / candidate / candidate / original,
two rows, one process per measurement. K=5120, O=17408:

| Operation | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Product | 199.990005 | 130.112015 | 130.112015 | 200.000000 |
| SwiGLU | 394.873993 | 202.565994 | 202.460999 | 394.880005 |

K=17408, O=5120:

| Operation | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Product | 201.834000 | 121.599998 | 122.176003 | 207.102997 |
| SwiGLU | 398.954987 | 204.478989 | 204.543991 | 401.993011 |

Two-row product costs fall 34.94% and 40.39%; SwiGLU costs fall 48.71%
and 48.93%. Candidate logical weight rates are 770.64/822.65 GB/s for
products and 990.26/980.58 GB/s for SwiGLU. They count duplicate weight
bytes per output token, so they are not physical DRAM bandwidth.
All output hashes match. One-row timing has up to 3.4% unexplained
spread; no one-row microbench gain is claimed. The changed translation
unit's standalone nvcc phase times sum to 1.367 seconds.

Standard `basalt-bench -t conv -p 2048 -r 1`, seed 42, context 4096,
one request, no prompt cache; T1 / T2 / T2 / T1 in one session:

| Metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Tokens/s | 28.9404 | 40.0218 | 40.0755 | 28.9571 |
| ms/window | 34.5537 | 44.8667 | 44.8065 | 34.5339 |
| Passes/s | 28.9404 | 22.2883 | 22.3182 | 28.9571 |
| Output tokens | 1072 | 1072 | 1072 | 1072 |
| Windows | 1072 | 597 | 597 | 1072 |
| 2110-token prefill ms | 3221 | 3279 | 3278 | 3222 |

All runs finish at the stop token. Both MTP runs accept 475 of 588
offered tokens (80.78%) and produce 1.79564 tokens/window. A window is
more expensive, but fewer windows reduce decode time by 27.72%, from
37030.95 to 26767.45 ms on average, raising throughput 38.34%.
Prefill costs 1.77% more. The previous idle API remains resident.

An independent default-path integration ABBA compares shared-address
baseline `955993029374cd9678df6f368f83bc27a0707e9a77147cdebb95c1a414019891`
with the normal combined binary, FP16 T1 in both. ms/window is
34.5514/34.5235/34.5393/34.5906; passes/s is
28.9424/28.9658/28.9525/28.9096. All produce 1072 tokens and stop;
2110-token prefill is 3223/3220/3220/3221 ms. The default decode
difference is within the observed spread.

## Evidence and remaining checks

The private cache/MTP archive contains frozen sources and patches,
compile commands, raw protocol output, quality rows, scorer source,
telemetry and the `mtp-v4-*`, `mtp-pair-v4-*`, `mtp-cancellation-*` and
`cache-mtp-*` records. Prototype binaries linked against the wrong
library are excluded from performance conclusions; the qualified runs
replace `libwindow_gemm.a` and record their executable hashes.
The archive SHA-256 is
`d3b8ec40e22b9a1489b926939f66644275406f444724d53dd63673db45c16467`;
its off-machine copy and all 662 manifest entries have been verified.

See the [comparison with MTP in both engines](../architecture/turing-llama-mtp.md)
and the [non-speculative llama.cpp baseline](../architecture/turing-mtp-comparison.md).
Long-context MTP performance, matching chat-reference quality,
concurrency, other model packs and Windows runtime remain pending.
Owner TBD: run a paired 256K MTP experiment and matching chat gate
before extending these claims.

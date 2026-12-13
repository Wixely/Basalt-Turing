# Turing NVFP4 matrix experiment

Status: 2026-12-07. Review: 2026-12-14. Owner: agent.

An experimental engine reuses the existing NVFP4 MMQ implementation for
the dense model. It converts GPU weight planes to block layout in place
after loading, using one temporary matrix buffer. It neither creates
another model file nor retains a second GPU weight representation.
The selected backend and deployed API remain unchanged.

The conversion deduplicates aliased matrices and rejects inconsistent
shapes. The existing block products then quantize activations to Q8.
Attention and GDN prompt products apply the tensor scale after MMQ,
matching the scale convention already used by the FFN and residual paths.
The vocabulary head retains its FP8 window product.

These changes affect numerical precision. The prototype stays outside the
normal build until its quality checks qualify it. A production integration
must put weight preparation behind the shared backend interface and
preserve the Blackwell path.

## Short engine comparison

The baseline is revision `4cb8b7550e0610259771ee8a65568c4bf172486f`,
binary SHA-256
`5bc6de498a8b485007010353c74be557e6316e2997243c735aab627f42872f2b`.
The candidate applies the archived model and forward source changes to
that revision; its binary SHA-256 is
`a6f6962b8a7ce97c2d8a449309bc3849b8f85065521322a6c7677aefd102b9b7`.

Both run the same Qwen3.8-27B native NVFP4 pack at a 250 W power limit,
with unlocked clocks, all dense weights in VRAM and no expert tiers.
An idle API engine remains resident in both cases. Every measurement
starts a fresh process, with FP16 KV, context 4096, one running request
and no drafting. CUDA 13.0.88, GCC 13.3.0 and driver 620.70.10 are used.

The five-token direct prompt generates 32 tokens. Decode time counts the
31 steps after the first token. The separate counting fixture uses
`basalt-bench`, seed 42, and 21 single-token windows.

| ABBA order | Build | Direct decode ms | Fixture ms/window | Fixture passes/s |
|---|---|---:|---:|---:|
| A1 | Selected | 2565 | 79.3667 | 12.5997 |
| B1 | MMQ | 1754 | 54.0095 | 18.5153 |
| B2 | MMQ | 1754 | 53.9762 | 18.5267 |
| A2 | Selected | 2575 | 79.7524 | 12.5388 |

Mean direct decode time falls 31.8%; mean fixture window time falls 32.1%.
All four direct token streams are identical. These short workloads do
not establish sustained throughput or a win over llama.cpp.
Two-second telemetry peaks at 80.53 C without sampled thermal slowdown;
the gaps between samples remain unqualified.

## Initial quality check

Both engines score the same first two wikitext chunks through the decode
path at T=1, with 510 scored rows. The reference prefix preserves the
full header and token chunks, followed by the first two distributions.

| Metric | Selected | MMQ |
|---|---:|---:|
| Mean KLD | 0.0201863 | 0.0178719 |
| Top-1 agreement | 93.1373% | 93.1373% |
| PPL | 6.03000 | 6.07633 |
| BF16 reference PPL | 6.04681 | 6.04681 |

This slice has too few independent chunks to qualify a changed default.
Full coverage and paired error bars remain required. The longer quality
run reaches software thermal slowdown near 82.6 C and clocks of 300 MHz;
its timings do not support performance claims.

The published full reference is `qwen38-27b-bf16-base.kld`, SHA-256
`9ffb3bd9ca44bd10b7fbf1f52b6691aad929778704299f084e65fdd19e482f30`,
from dataset revision `50798d4037e351269c35ef0bd4677ecfd7080b63` of
`jesdga/basalt-kld-bases`. The full file is downloaded and checksum-verified
in temporary memory storage. The two-chunk prefix SHA-256 is
`a0261efd98ca77def0cc059c239ee32e6162c8682e5afb72fcbe866e37f4668b`.
A matching published chat reference remains unavailable.

## Evidence and next checks

The retained `mmq-engine-evidence.tar.xz` bundle has SHA-256
`a93bcc860cfcdca9eb3c0cd5c52cfd59585a2a4eaff5bd3887906c4cb6c2c377`.
It contains source copies, the patch and build command, exact measurement
and quality commands, fixture, input ids, raw ABBA output, engine hashes,
quality rows and telemetry. It excludes binaries and model data.

Owner agent: compare the existing vector product for single-token decode,
then run full paired wikitext checks on the promising candidate. Obtain a
matching chat reference before claiming the chat suite is complete.
Owner user: check cooling and chassis airflow before sustained performance
validation. The existing llama.cpp installation remains the speed target.

The subsequent [vector experiment](turing-mmvq-engine.md) reuses the same
weight preparation and reduces the measured single-token window cost.

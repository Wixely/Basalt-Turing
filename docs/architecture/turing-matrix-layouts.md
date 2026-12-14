# Turing multi-warp matrix products

Measured 2026-12-08. Review 2026-12-15. Owner: agent.

Four warps cooperate on each NVFP4 output row. The measured candidate is
9.515% faster than the starting packing build on the long decode fixture.
The paired 100-chunk wikitext quality gate passes within its error bars.
The 20% performance target remains open.

## Layout and parity

The 128-thread block reads one output row. Each warp accumulates a distinct
part of the existing packed-weight product, reduces within its warp, and
writes a shared partial. The first thread combines the four partials in
warp order. Scale and residual epilogues and the combined gate/up/SwiGLU
operation retain their shared interfaces. Weight and activation formats
remain unchanged.

The layout changes FP32 summation order. CPU-reference checks pass for five
geometries, including both real FFN shapes, all encoding combinations,
small rows, null scales and residual epilogues. Prefixes, relocation and
graph replay preserve output bits. At 17408 x 5120, packed-reference maximum
absolute and relative errors are 1.66893e-6 and 9.78117e-7; at 5120 x 17408
they are 2.95788e-6 and 7.84239e-6.

The new product hashes for those two fixtures are `bc2aa6cfea2d4750` and
`2e0050bd2960c7fa`. Fused SwiGLU hashes are `9d72857f57ca3363` and
`d7f29c7e16f7d076`. These hashes refer to the tested compiler and fixture.

## Performance and provenance

The configuration matches the [packing baseline](turing-packing.md):
one RTX 8000 at 250 W, unlocked clocks, all dense weights on the GPU,
FP16 K/V, context 4096 and one running request. There are no expert tiers,
drafting or vision, and the same idle API engine remains resident.

The first candidate uses two unrolled iterations. Its long-fixture ABBA
against the previously qualified single-warp loop is 9479.600, 9224.150,
9228.250, 9473.750 ms for 255 decode windows, a 2.715% rate gain.
The baseline and candidate SHA-256 values are:

```text
a0fea19e2bab3003ddb437b8454db677fde4682c9c888d10d135d47c2a236392
c76beb0b701bc12aad1128a9768923915209a94095fba6b4577376734ca037d4
```

A nearby schedule without loop unrolling preserves the new matrix hashes.
Its direct ABBA against the starting packing build is:

| Fixture | A1 baseline | B1 candidate | B2 candidate | A2 baseline | Rate gain |
|---|---:|---:|---:|---:|---:|
| Long, 1954 input tokens | 10093.700 | 9214.050 | 9220.050 | 10094.400 | +9.515% |

Starting baseline SHA-256:
`6666c5f9acf3b37310c58a588f3739ff30c2317b3d6fd41ee5747f3e84376e0c`.
Measured no-unroll candidate SHA-256:
`31f67c2473595a3fd15ed97a1e49f43ca80f19d97f006f73f2d4a8034660f57d`.

Each process handles three requests, retaining the first request separately
and averaging requests two and three for warm timing. All requests generate
256 tokens and 255 subsequent decode windows, without prefix reuse.
One of the three generated sequences differs from the previous summation
layout in both candidate processes. This is a numerical change, so greedy
identity is not the quality claim.

The normal CMake integration has SHA-256
`bd73a9d8a27885e904f04cffd7fdd0fde6f3d5a17e1b7ec5ab8d6c9580d636ff`.
All three GPU parity suites pass. Its checked greedy output and all 510
prefix quality rows match the numerically qualified four-warp candidate.
Its own performance measurement and deployment remain pending while
additional experiments continue.

## Paired quality

Both baseline and candidate score 100 chunks and 25,500 rows against the
same BF16 reference, at T=1 with the configuration above. The baseline's
complete row file also matches the earlier qualified block-product gate.

| Metric | Starting baseline | Four-warp candidate |
|---|---:|---:|
| Mean KLD | 0.0228111742 | 0.02277483645 |
| Top-1 agreement | 93.27058824% | 93.34117647% |
| PPL | 6.82810 | 6.82758 |
| KLD p99 | 0.226854 | 0.227960 |
| Maximum KLD | 5.703110 | 6.030184 |

From 2,000 whole-chunk bootstrap draws, seed 42, percentile 95% intervals:
KLD difference -0.00003634 [-0.00016220, 0.00008382], top-1 difference
+0.07059 percentage points [-0.03137, 0.17647], and candidate/baseline PPL
ratio 0.99992295 [0.99947125, 1.00036023]. These results do not establish
a statistically significant quality improvement. They meet the aggregate
quality bar within the paired error bars.

The worst row remains chunk 80, position 380, with increased KLD. Rows
above KLD one increase from 13 to 14. Preserve these outliers when assessing
the change; averages alone omit that cost. Matching chat-reference coverage
and Windows execution remain unverified.

The command is the earlier full-gate command with each exact engine above,
`--kld 100 --kld-t 1`, the same BF16 reference and pinned placement. Exact
commands, complete rows, scorer source and output, telemetry and source
snapshots are retained privately with the evidence.

The privately retained `matrix-pass2-evidence.tar.xz` has SHA-256
`9ce714ada88d6cac7bd6c84acdd068f9e0d9a4aab30be67555ed73c100a7fb1c`.
Its complete input manifest verifies in the off-machine copy. Model data,
executable binaries and private API configuration are excluded.

## Next work

The [combined comparison](turing-final-comparison.md) measures the exact
normal binary with the qualified head and recurrence changes against both
the starting baseline and llama.cpp. Its evidence archive verifies
off-machine and the measured binary passes API deployment checks. Owner
agent: measure complete request latency after the successful
[near-limit check](turing-context-limit.md). Preserve the starting baseline
when reporting progress toward 20%.

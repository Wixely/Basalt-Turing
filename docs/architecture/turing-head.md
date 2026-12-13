# Turing FP8 vocabulary head

Measured 2026-12-08. Review 2026-12-15. Owner: agent.

The FP8 product reads eight weights and eight BF16 activations per lane,
keeps eight independent FP32 accumulation chains, then combines them before
the existing warp reduction and tensor scale. Aligned rows use wide loads;
unaligned pointers and tails assemble the same values through scalar reads.
The shared interface and weight format are unchanged. This source belongs
to the Turing backend; the Blackwell product is separate.

## Parity and numerical qualification

The new summation order changes output rounding. CPU-double checks cover
all 256 FP8 encodings, the real 248320 x 5120 head, prefix widths, relocation,
graph replay, leading rows, K=129 and K=194 tails, and all four combinations
of aligned and shifted weight/activation pointers. Shifted cases match the
aligned result bitwise. At the real head geometry, maximum absolute error
is 0.000316620 and maximum relative error is 9.31776e-7.

The FP8 encoding hash remains `90d24e2fdaa88bcd`. The deliberately changed
head hash is `30815f4a8d686e73` and the full window-test aggregate becomes
`3c70470cdc00bad5`. The NVFP4 encoding hash remains `5a315e3288b889a5`.

The full paired gate scores 100 chunks and 25,500 rows against the same
BF16 reference as the [four-warp products](turing-matrix-layouts.md).
The baseline is the original packing integration, so these results cover
both changed matrix reductions and the FP8 head.

| Metric | Starting baseline | Four-warps plus head |
|---|---:|---:|
| Mean KLD | 0.0228111742 | 0.0227748436 |
| Top-1 agreement | 93.27058824% | 93.34117647% |
| PPL relative to BF16 | 1.012905566 | 1.012827519 |

From 2,000 whole-chunk bootstrap draws, seed 42, percentile 95% intervals:
KLD difference -0.0000363306 [-0.000162198, 0.0000838333], top-1 difference
+0.0705882 percentage points [-0.0313725, 0.176471], and candidate/baseline
PPL ratio 0.9999229475 [0.9994712576, 1.000360236]. The aggregate bar passes
within the paired error bars; a quality improvement is not established.
The worst row remains chunk 80, position 380, with KLD increasing from
5.703110 to 6.030184. Rows above one increase from 13 to 14.

The exact command and reference checksum follow the
[precision report](../precision/qwen38-27b.md#turing-fp8-head).
The normal project integration passes all four GPU suites and matches the
qualified head prototype's checked 32-token output and all 510 prefix
quality rows. This identity check covers integration and the selected
bitwise-neutral GDN change; it is not another full 100-chunk run.

## Performance and provenance

Both engines use one RTX 8000 at 250 W with unlocked clocks, all dense
weights on the GPU, FP16 K/V, context 4096 and one running request.
There are no expert tiers, drafting or vision. The same idle API remains
resident. Each process handles three requests, retaining the first request
separately and averaging requests two and three for warm timing. Each
request generates 256 tokens and 255 subsequent decode windows.

| Long fixture, 1954 input tokens | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Warm decode ms | 9218.100 | 9077.250 | 9078.700 | 9232.650 |

The head gives a 1.624% rate gain over the four-warp prototype. The isolated
head test reports 3692.032 versus 2765.904 us/call, with candidate logical
weight bandwidth 459.668 GB/s. Eight repetitions and two rotated copies
make this a diagnostic measurement; the engine comparison supports the
performance claim. Other tested vector widths lose or give weaker results.
The measured head translation unit's compiler phases total 1.414 seconds.

Performance baseline SHA-256:
`c76beb0b701bc12aad1128a9768923915209a94095fba6b4577376734ca037d4`.
Head candidate, also used for the full quality gate:
`a1ce52bae46c0bdbb932f6fb2e8862afa5b235b8497fb16b49db4847ccb7ca01`.
Quality starting baseline:
`6666c5f9acf3b37310c58a588f3739ff30c2317b3d6fd41ee5747f3e84376e0c`.
Normal combined integration:
`66a283812558b8d3f3b4df80098d6d1135797cc842457333126f5e394f2dc44c`.

Raw ABBA requests, complete quality rows and paired scorer output are
retained privately as `head-r3-v8p-*`, `head-full-candidate*` and
`head-full-paired.txt`; normal-build checks use `final-normal-*`.
These names locate evidence outside the repository and are not public links.

## Remaining work

The [combined comparison](turing-final-comparison.md) records the exact
normal-binary measurements, fresh profile and successful API deployment.
Its final evidence archive verifies off-machine. Matching chat-reference
coverage and Windows execution remain unverified, owner TBD.

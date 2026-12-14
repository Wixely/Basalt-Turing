# Turing vector lookup and fusion experiments

Status: 2026-12-07. Review: 2026-12-14. Owner: agent.

The [vector engine](turing-mmvq-engine.md) experiments produced a smaller
NVFP4 lookup and fused output steps. The qualified implementation now runs
in the normal engine and API, with MMQ prompt products. The Blackwell
reference path retains its existing arithmetic. See the
[matched engine comparison](turing-comparison.md) for current performance
and deployment checks; the tables below record the earlier experiments.

The lookup decodes positive magnitudes with byte permutations, applies
packed byte signs and feeds signed DP4a products. Each output keeps a
fixed FP32 accumulation and warp reduction. Separate variants incorporate
the tensor scale, the BF16 residual add, or both FFN products and SwiGLU.
The combined FFN kernel reads each activation for gate and up together.

The source baseline is `4cb8b7550e0610259771ee8a65568c4bf172486f` plus
the archived scratch changes. Candidate binary SHA-256 values are:

| Candidate | SHA-256 |
|---|---|
| Lookup | `70508400975a79f8360485e9cb846001ccdbf725502973a1a30594ba78482f50` |
| Scale and residual | `f3de5505637913b78ee74fbcd80c09db8268674fedb47b89f3fce6c1a72ed715` |
| Combined FFN | `505b7f7b5730eeaa9e39776b39d7462bea4bd7702e2716cb2a7f5d49d2019135` |

## Parity

The probes check both dense model dimensions, 17408x5120 and 5120x17408,
against CPU double-precision products of dequantized weights and actual
Q8 activation codes. They also cover all 16 NVFP4 codes and all 256 scale
byte patterns. Prefix widths 1, 2, 4 and 8 against 9, token relocation,
zero rows and graph replay preserve the checked output bits.

Relative RMS against the packed CPU reference is at most 1.31e-7.
The exhaustive encoding case has maximum absolute error 0.0078125 at
large scale values, with relative RMS 5.23e-8. Its larger error against
unquantized inputs includes Q8 activation quantization and does not
describe the model's actual scale distribution.

Fused scale and residual operations match the existing separate kernels
bitwise at scales 0, 0.13, -0.5 and 1. The FFN test uses distinct matrices
and matches separate products followed by the existing scaled SwiGLU,
including prefixes, relocation and graph replay.

## Short engine measurements

All comparisons use a 250 W limit, unlocked clocks, all dense weights on
one RTX 8000, no expert tiers and the same idle API engine resident.
Each run starts a fresh process, with FP16 KV, context 4096, one running
request and no drafting. Cooling happens before the process starts,
outside the fixture's warm-up and request order.

The counting fixture has 21 single-token windows and seed 42. Each row
below is a separate ABBA comparison, in ms/window.

| Baseline to candidate | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Existing MMVQ to lookup | 41.8381 | 38.4381 | 38.4476 | 41.7952 |
| Lookup to scale/residual fusion | 38.3095 | 38.1143 | 38.0714 | 38.3667 |
| Scale/residual fusion to combined FFN | 38.1190 | 37.6095 | 37.6429 | 38.1952 |

The combined FFN gives 26.5890 and 26.5655 passes/s on this fixture.
These numbers are separate from the following same-prompt comparison
with llama.cpp.

Both engines receive the same five prompt ids and generate 32 tokens.
The table counts the 31 decode steps after the first token. The control
uses the installed llama.cpp build 12977, commit `1579b0254`, its existing
Q4_K_M model, all GPU layers, Flash Attention and FP16 K/V. Sandstone uses
the native NVFP4 pack. The weight quantizations differ.

| ABBA order | Engine | Decode ms |
|---|---|---:|
| A1 | llama.cpp | 1235.576 |
| B1 | Combined FFN prototype | 1227 |
| B2 | Combined FFN prototype | 1228 |
| A2 | llama.cpp | 1239.157 |

Mean decode time is 1237.3665 versus 1227.5 ms, a 0.797% reduction.
That is 25.0532 versus 25.2546 decode steps/s. Two-second telemetry peaks
at 81.66 C without sampled thermal slowdown. This is a small lead on one
short workload; it establishes neither sustained throughput nor a win
across a full prompt mix. First-use llama.cpp prompt work takes about
17 seconds and is accounted for separately from decode.

## Comparison after the fan replacement

The card's fans changed during the earlier experiments. Treat the small
lead above as provisional. A fresh ABBA comparison after the replacement
uses the same engine settings, prompt, model files and idle API residency.
The first integrated build has SHA-256
`6aa8bce5f6d902827b4ff71ff829c344a1dcef5c7ab03eec2590dc9e7d4f2ef3`.

| ABBA order | Engine | Decode ms |
|---|---|---:|
| A1 | llama.cpp | 1231.777 |
| B1 | Integrated combined FFN | 1208 |
| B2 | Integrated combined FFN | 1209 |
| A2 | llama.cpp | 1229.531 |

Mean decode time is 1230.654 versus 1208.5 ms, a 1.800% reduction.
The rates are 25.1899 versus 25.6516 decode steps/s at 250 W.
Two-second telemetry peaks at 37.25 C without sampled thermal slowdown.
The short workload and different weight quantizations still limit this
comparison. The two-chunk integration check reproduces all 510
prototype quality rows exactly; its one-second telemetry peaks below
46 C. The existing API configuration has been restored.

The retained `vector-fans-evidence.tar.xz` has SHA-256
`1719134cf2d8da1ea294950358c23acf3808bb1c5eef827cb989bffad1624ae8`.
It contains the integration patches, build and parity results, raw
comparison outputs, commands and cooling telemetry. It excludes the
running full quality check.

## Quality and remaining checks

On the same two BF16-reference chunks, all 510 quality rows are identical
between the lookup, scale/residual and combined FFN builds. Mean KLD is
0.0181049, top-1 agreement 93.1373% and PPL 6.06455. The selected engine
gives 0.0201863, 93.1373% and 6.03000; BF16 reference PPL is 6.04681.

Whole-chunk paired bootstrap, 2,000 draws with seed 42, gives a KLD
difference of -0.00208147 with 95% interval [-0.00247140, -0.00169155],
zero top-1 difference, and candidate/baseline PPL ratio 1.00573 with
interval [0.998617, 1.01289]. Two independent chunks are insufficient to
qualify a changed default.

The retained `vector-engine-evidence.tar.xz` has SHA-256
`cef5aa5f3a9cdad180397bd88a5dda1aa920713465b4b3dc77e7fea7ef2c8618`.
It includes sources, build commands, exact benchmark commands, raw ABBA
results, quality rows, reference checksums, telemetry and unchanged
upstream licence notices. The source and reference provenance continue
from the linked MMQ and MMVQ experiment bundles.

The backend currently permits one verification token without a drafter.
The request path clamps a requested three-token KLD window to one, even
when the report records the requested width. Those runs establish
single-token parity only. The full paired check therefore requests
`--kld-t 1` explicitly. Earlier full attempts were interrupted and do
not qualify the candidate.

The integrated backend completed the full 100-chunk paired wikitext gate.
Mean KLD and top-1 agreement improve, while PPL stays within the paired
error bar. The maximum KLD rises on one existing outlier. The
[precision page](../precision/qwen38-27b.md#turing-nvfp4-block-products)
records the complete results, commands, binary and source identities,
and retained evidence. Peak sampled temperature is 60.56 C without
sampled thermal slowdown.

The normal build and API checks pass. The wider warm comparison gives
small short-prompt wins, with a remaining long-context gap. Owner agent:
optimize the measured attention cost and repeat that comparison. Matching
chat-reference coverage remains pending, owner TBD. Windows execution
remains unverified.

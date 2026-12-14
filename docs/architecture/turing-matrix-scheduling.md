# Turing matrix scheduling

Measured 2026-12-07. Review 2026-12-14. Owner: agent.

The two-iteration NVFP4 matrix loop improves measured warm throughput by
6.70% on the conversation fixture and 6.52% on the long fixture, relative
to the [packing integration](turing-packing.md). The 20% improvement target
remains open.

The [multi-warp products](turing-matrix-layouts.md) record the next measured
gain and its full paired numerical quality gate.

## Implementation and parity

The loop keeps the sub-block index constant for each lane and advances
the block index directly. Restricted pointers permit read-only cached
loads, and two iterations are unrolled without changing accumulation
order. The common interfaces, packed weights and activation bytes are
unchanged. This source is compiled only for the Turing backend.

Five matrix geometries pass CPU-reference, epilogue, null-scale, prefix,
relocation, zero-row and graph checks. Complete product and fused SwiGLU
output hashes match the frozen baseline for each geometry. The real FFN
geometries give:

| Rows x columns | CPU packed max absolute error | Max relative error | Product hash | SwiGLU hash |
|---|---:|---:|---|---|
| 17408 x 5120 | 1.61678e-6 | 1.38476e-6 | `8763c7612caee72e` | `67f2394224876f64` |
| 5120 x 17408 | 4.12762e-6 | 1.85185e-6 | `176b3327c88207d4` | `206bc9ca303e5010` |

Error against the frozen baseline is zero. These fixture hashes refer to
the tested compiler and standard library; the random-normal generator is
not a cross-platform bitstream specification.

The normal CMake build passes all three GPU parity suites, with the same
matrix hashes. Its 32-token greedy output and all 510 prefix quality rows
match the previously qualified build. This is an integration identity
check after the earlier full wikitext gate, not a fresh 100-chunk run.

## Engine measurements

Baseline engine SHA-256:
`6666c5f9acf3b37310c58a588f3739ff30c2317b3d6fd41ee5747f3e84376e0c`.
Measured prototype SHA-256:
`a0fea19e2bab3003ddb437b8454db677fde4682c9c888d10d135d47c2a236392`.
Normal integration SHA-256:
`5e09bc7c55fca3ee15d66feb4e1096878c8b74c25d4d3303db1f0fb94f0cc3f4`.

Both runs use native Qwen3.8-27B NVFP4 weights on one RTX 8000 at 250 W,
unlocked clocks, FP16 K/V, context 4096 and one running request. All dense
weights stay on the GPU; there are no expert tiers, drafting or vision.
The same idle API engine remains resident. Model, image, input fixtures
and driver follow the packing integration. The API remains on the earlier
selected binary while experiments continue.

Each process handles three requests, retaining the first request separately
and averaging requests two and three for warm timing. The ABBA order is
baseline, candidate, candidate, baseline. Values are milliseconds for 255
decode windows; each request generates 256 tokens with no prefix reuse.

| Fixture | A1 | B1 | B2 | A2 | Candidate steps/s | Rate gain |
|---|---:|---:|---:|---:|---:|---:|
| Conversation, 39 input tokens | 9896.800 | 9279.700 | 9272.450 | 9897.900 | 27.4901 | +6.698% |
| Long, 1954 input tokens | 10092.550 | 9476.300 | 9475.150 | 10093.650 | 26.9109 | +6.515% |

All three generated token sequences match across all four processes in
each comparison. Peak sampled temperature is 51.31 C for conversation and
53.41 C for long, with no sampled thermal slowdown. Model loading varies
across experiments and is excluded from these decode timings.

The normal integration passes parity and quality identity; its own engine
performance comparison and deployment remain pending. Prototype timing
does not substitute for measuring that exact executable.

The privately retained `matrix-pass1-evidence.tar.xz` has SHA-256
`3d3679e5b884f74d7caaab09d5377bf9f36f264e671e1f5c695f02a114019caa`.
All 431 input checksums verify in the off-machine copy. It includes these
ABBA runs, frozen checks, quality identity, normal-build checks, exact
sources and commands, and completed negative experiments. It excludes
model payloads, executable binaries and private API configuration.

## Diagnostic timings

The isolated matrix test reports the following single-token timings.
Its brief repetitions are diagnostic; the engine ABBA above supports
the performance claim.

| Operation | Baseline us | Candidate us | Candidate logical weight GB/s |
|---|---:|---:|---:|
| 17408 x 5120 product | 114.672 | 106.019 | 472.886 |
| 17408 x 5120 gate/up/SwiGLU | 223.334 | 208.480 | 480.958 |
| 5120 x 17408 product | 121.779 | 108.947 | 460.177 |

A separate streaming read probe over 512 MiB sustains 538.9 to 539.9 GB/s
at 250 W. This measures a simpler access pattern and does not establish
an engine ceiling. It suggests that further memory and scheduling work
deserves measurement.

Hoisting or aliasing changes alone give little isolated improvement.
Packed sign and scale decoding alternatives preserve frozen outputs but
show no useful gain in these tests. Cache bypass, cache prefetch and
larger loop unrolls can regress. Vocabulary-head unrolls also fail to
improve the isolated result materially. These alternatives are excluded.

## Next work

Owner agent: measure the exact normal integration, test the promising
multi-warp matrix layout in the real engine, and retain only measured
winners. Multi-warp reductions change output rounding and require the
paired quality gate before selection. Preserve the starting baseline
when reporting progress toward 20%; do not reset it after each gain.
Finish by archiving evidence, deploying the selected measured binary and
checking the API. Wider fixture coverage and Windows validation remain
pending; Windows owner TBD.

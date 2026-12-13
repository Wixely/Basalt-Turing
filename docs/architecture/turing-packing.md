# Turing packing integration and performance review

Measured 2026-12-07. Review 2026-12-14. Owner: agent.

The normal project candidate beats llama.cpp on the three measured warm
decode fixtures. Its long-context lead remains small and needs wider
coverage before a general performance claim.

The [matrix scheduling experiments](turing-matrix-scheduling.md) measure
further gains against this packing baseline.

## Changes and validation

The backend uses packed NVFP4 weights with Q8_1 activations and signed DP4a
products. Earlier changes fused tensor scales, residual adds and the FFN
gate/up/SwiGLU products. This integration adds:

- Shared attention split weights and skipped softmax work for unused rows.
- RMS normalization and Q8_1 packing in one kernel, preserving the existing
  reduction and rounding order.
- Reuse of the GDN recurrence's packed output, with rounding matched to
  the standalone activation packer.

The normal CMake build passes all three GPU parity suites: attention, GDN
and NVFP4 blocks. New normalization checks cover 32 deterministic cases,
FP32 and BF16 inputs, CPU references, prefixes, relocation and graph replay.
The frozen normalization hash is `12bfef70e65ddfe0`; the long-attention
FP32 and gated-BF16 hash is `85c9f4867d13dd69`.

The candidate reproduces the previous qualified build's 32-token greedy
output and all 510 prefix quality rows. This checks integration after the
[100-chunk paired wikitext gate](../precision/qwen38-27b.md#turing-nvfp4-block-products);
it is not another full 100-chunk run. Matching chat-reference coverage and
Windows execution remain unverified.

Blackwell GDN PTX and forward host instructions match the baseline.
Attention PTX differs only by one address conversion moving after the
dependency wait; its remaining instructions match. Blackwell runtime
has not been tested.

## Matched engine comparison

Candidate SHA-256:
`6666c5f9acf3b37310c58a588f3739ff30c2317b3d6fd41ee5747f3e84376e0c`.
The candidate comes from the normal project CMake build, linked to a
separate output while the selected API binary remains unchanged.

Configuration and model/image hashes follow the
[earlier comparison](turing-comparison.md#configuration-and-provenance).
Both engines use one RTX 8000 at 250 W with unlocked clocks, all dense
weights on the GPU, FP16 K/V, context 4096 and one running request.
There are no expert tiers, drafting or vision. The same idle API binary
`abf142d5c21c95c1c203126bbc7196932a3bca37f9294d210c2db228cdbb97c7`
remains resident throughout. Peak sampled temperature is 54.59 C with no
sampled thermal slowdown after the fan replacement.

Each fixture runs llama.cpp, Sandstone, Sandstone, llama.cpp in order.
Each process handles three requests, retaining the first request separately
and averaging requests two and three for warm timing. Input tokens match;
prefix reuse is disabled and checked. Each request generates 256 tokens
and 255 subsequent decode windows.

Warm milliseconds for 255 decode windows:

| Fixture | A1 llama.cpp | B1 Sandstone | B2 Sandstone | A2 llama.cpp |
|---|---:|---:|---:|---:|
| Conversation, 39 input tokens | 10043.672 | 9899.400 | 9895.200 | 10047.534 |
| Prose, 20 input tokens | 10048.131 | 9892.400 | 9891.700 | 10036.379 |
| Long, 1954 input tokens | 10115.468 | 10092.700 | 10091.650 | 10127.202 |

| Fixture | llama.cpp steps/s | Sandstone steps/s | Sandstone rate change |
|---|---:|---:|---:|
| Conversation | 25.3842 | 25.7646 | +1.498% |
| Prose | 25.3927 | 25.7783 | +1.518% |
| Long | 25.1943 | 25.2671 | +0.289% |

These are observed differences from two processes per engine per fixture.
An independent prototype run also led on all three fixtures, by 1.431%,
1.482% and 0.259%. These runs do not establish coverage of other contexts,
concurrency levels or models. Weight quantizations differ: native NVFP4
versus llama.cpp Q4_K_M. This compares the two engine configurations.

Cold first requests remain separate. Llama.cpp takes roughly 18.9 to
19.2 seconds for 255 decode windows here, versus roughly 9.9 to 10.1 seconds
for Sandstone. The cause of llama.cpp's first-use overhead is not isolated.
Native prefix timing excludes the last prompt token and first selection,
so it must not be presented as complete time to first token.

The privately retained `packing-review-evidence.tar.xz` has SHA-256
`57b1f552a6361bc6260d8028eba52d2fd2480e160d43ea685ed10513111945c4`.
All 355 input checksums verify in the off-machine copy. It retains raw
comparisons, both complete traces, commands, candidate source, build and
parity results, quality identity checks and compiler evidence. Model
payloads, executable binaries and private API configuration are excluded.

## Remaining GPU costs

Fresh CUPTI captures of this candidate report zero dropped records. All
three requests' token sequences match the corresponding uninstrumented
run. The final 128 graph replays each contain 708 kernels, down from 884
before these changes, with every matrix role count checked.

| Component | Short ms/step | Long ms/step |
|---|---:|---:|
| FFN gate/up and SwiGLU | 14.221 | 14.221 |
| FFN down and residual | 7.604 | 7.604 |
| GDN QKV, Z and output projections | 7.898 | 7.900 |
| FP8 vocabulary head | 3.257 | 3.254 |
| Attention projections | 2.361 | 2.398 |
| GDN recurrence and output normalization | 1.597 | 1.594 |
| RMS normalization and Q8 packing | 1.105 | 1.106 |
| Attention QK, softmax and PV | 0.301 | 0.987 |
| Standalone Q8 packing | 0.177 | 0.177 |
| Attention split merge | 0.054 | 0.105 |
| Attention QK preparation | 0.073 | 0.073 |
| Other, including final RMS | 0.050 | 0.050 |
| Total kernel time | 38.698 | 39.470 |
| Graph span | 38.979 | 39.748 |

These are traced GPU durations, not headline engine timings. They sample
later decode contexts of roughly 167 to 294 and 2082 to 2209 cells. They
do not establish a hardware throughput ceiling or profile llama.cpp.

FFN products account for 56.4% of short-context kernel time; all matrix
products account for about 91%. Attention QK/softmax/PV and merge explain
about 96% of the 0.772 ms context-dependent increase in this capture.

The normalization microbenchmark can be slightly slower fused despite
the measured engine gain. An eight-call attention microbenchmark also
shows substantial first-to-last baseline drift: decode 176.684 to 150.708
microseconds and prompt 1710.088 to 1370.112. Candidate decode is 135.556
and 136.472 microseconds, but the drifting prompt baseline prevents a
prompt-speed claim. GDN is 22.784, 23.468, 22.512, 22.336 microseconds in
ABBA order; reuse saves the subsequent pack rather than proving a faster
recurrence kernel. These 250 W micro results require cautious interpretation.

## Next work

Owner agent, in priority order:

1. Inspect matrix-kernel instructions, memory access and register use,
   starting with FFN gate/up and down. Test loop-invariant hoisting before
   larger row-tiling changes. The compiler may already hoist those values;
   check generated code before expecting a gain. A 10% FFN-time reduction
   would save about 5.6% of current kernel time, assuming other costs hold.
2. Measure GDN projection and vocabulary-head alternatives in the real
   engine. The earlier FP8 decoder improved a synthetic test while slowing
   the engine, so isolated bandwidth results are insufficient.
3. Measure longer contexts before changing attention tiling. QK/softmax/PV
   remains its largest growing cost; preserve rounding and graph-position
   behavior when experimenting.
4. Consider the remaining 80 standalone packs and 16 attention-gate calls
   after matrix work. Their combined short-context cost is only about
   0.208 ms/step, so fusion has limited standalone upside.

Retain frozen-output checks and real-engine ABBA measurements for each
candidate. Broaden fixtures and concurrency to establish where the small
lead holds. Archive final source provenance and deploy the exact measured
binary with API checks. Matching chat quality and Windows verification:
owner TBD.

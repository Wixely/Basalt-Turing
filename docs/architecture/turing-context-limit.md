# Turing context-limit comparison

Measured 2026-12-08. Review 2026-12-15. Owner: agent.

The exact [combined candidate](turing-final-comparison.md) completes all
18 requests with 3,830 input tokens and 256 generated tokens, reaching
4,086 tokens within the 4,096-token allocation. The measured warm decode
gain is 12.213% over starting Sandstone and 12.477% over llama.cpp.

## Fixture and protocol

The existing long-document token fixture is extended inside its user
message by repeating 1,876 document tokens. Its final instruction and
assistant prefix remain present. Three requests use distinct leading
token ids, matching the existing fixture driver. This is a repeated-text
performance fixture, not a quality evaluation or broader context claim.

Binary, model, image and driver hashes follow the combined comparison.
Both engines use one RTX 8000 at 250 W, unlocked clocks, all dense weights
on the GPU, FP16 K/V, context 4096 and one running request, with no expert
tiers, drafting or vision. The same newly deployed candidate API remains
idle throughout this comparison. The earlier three-fixture comparison
keeps the previous API binary resident, so absolute differences between
the two sessions do not isolate context alone.

The six-process order is llama.cpp, starting Sandstone, candidate,
candidate, starting Sandstone, llama.cpp. Each process handles three
requests; warm timing averages requests one and two. Every request has
the expected prompt/generation counts, and llama.cpp reports zero prompt
reuse. All six same-binary repeat pairs reproduce their complete generated
token sequences, including the first token.

## Decode results

Milliseconds for 255 subsequent decode windows, in the full run order:

| Request group | L1 | S1 | C1 | C2 | S2 | L2 |
|---|---:|---:|---:|---:|---:|---:|
| Warm mean | 10175.224 | 10152.600 | 9046.450 | 9047.100 | 10150.750 | 10175.852 |
| Cold request zero | 18721.006 | 10152.200 | 9039.800 | 9039.900 | 10152.600 | 19314.913 |

Warm rates are 25.0601 steps/s for llama.cpp, 25.1190 for starting
Sandstone and 28.1868 for the candidate. Native NVFP4 and llama.cpp
Q4_K_M weights differ. Two processes per engine do not establish coverage
of other workloads or a general engine speed ranking.

Telemetry contains 236 two-second samples, peaks at 54.41 C and reports
250 W throughout with no sampled software thermal slowdown. The large
llama.cpp cold first-use cost remains separate and unexplained.

Native warm prefix times remain around 5.63 seconds in both builds;
llama.cpp prompt timing is around 5.45 seconds. These timers have different
boundaries: the native prefix excludes its final prompt token and first
selection. They do not establish a complete time-to-first-token comparison
or an end-to-end request throughput gain equal to the decode gain.

## Evidence and next work

The final GPU trace has zero dropped records, 128 checked graph replays
with 708 kernels each, and complete generated-token identity against the
uninstrumented candidate for all three requests. Kernel time is 35.448
ms/step and graph span 35.737 ms/step. FFN gate/up and down take 19.451 ms,
the FP8 head 2.693 ms, attention QK/softmax/PV 1.275 ms and split merge
0.108 ms. Attention arithmetic and merge together are about 3.9% of kernel
time even at this context.

The earlier 1,954-token trace gives 1.000 ms for QK/softmax/PV and 0.106 ms
for merge. Most matrix costs stay nearly constant. The attention source
deals 32-cell chunks across up to 64 splits; work runs in parallel, so
elapsed kernel time need not grow proportionally with token count. This
source structure and the small attention share are consistent with the
modest total latency increase. The separate API residency and absence of
hardware counters limit a stronger causal claim.

Private evidence uses `engine-near-limit-v1-*` and `prompt-mix/near-limit*`.
Exact commands, all request outputs, input/final hashes, complete token
identity checks and telemetry are retained. The candidate executable and
installed API remain unchanged after the comparison.

The matching trace uses `final-limit-profile*`. The off-machine
`limit-performance-evidence.tar.xz` has SHA-256
`15f7763d9a84f19880b5da935e4cd0103b242a34ad50f6fa2d212bb9058975c7`.
Its archive checksum and all 81 input checksums verify. It includes the
context-limit requests and trace, repeat checks, cleanup manifest and fresh
model checksums. Both model payloads retain their original SHA-256 values;
no duplicate model payload is archived.

Owner agent: collect complete request timing as a separate next measurement.
Windows execution and matching chat-reference
quality remain unverified, owner TBD.

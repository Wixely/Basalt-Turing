# Turing engine comparison and profile

Measured 2026-12-07 after the GPU fan replacement. Review 2026-12-14.
Owner: agent.

The [packing integration](turing-packing.md) is the latest comparison and
puts Sandstone ahead on all three fixtures, with a narrow long-context margin.
The tables below retain the earlier block-product baseline and its profile.
These are Qwen3.8-27B engine comparisons with different
weight quantizations: native NVFP4 versus the installed Q4_K_M GGUF.

## Configuration and provenance

Both engines use one RTX 8000 at 250 W, unlocked clocks, all dense weights
on the GPU, FP16 K/V, context 4096 and one running request. There are no
expert tiers, drafting or vision. The same idle API engine stays resident
through the comparison. Two-second telemetry peaks at 54.75 C without
sampled thermal slowdown.

Sandstone uses the qualified source patch recorded in the
[precision results](../precision/qwen38-27b.md#turing-nvfp4-block-products),
integrated by commits `8952a69a` and `4c1c404c`. Its benchmark engine SHA-256
is `d644eb435cf1d5369b045c0b44e003abeb5cc128955d35d65686a340161be454`.
The idle API engine during this comparison has SHA-256
`5bc6de498a8b485007010353c74be557e6316e2997243c735aab627f42872f2b`.

The native model SHA-256 is
`5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba`.
The GGUF SHA-256 is
`e11441c6ceb9c824e86ac14bd6bdf47a67342da598e7a725e12a7fc6c3223311`.
The native image is
`sha256:0372147e2b3daa1baa5c6aa9b90ae5de2f926e25742650f91fa24dbca9cc645a`.
The llama.cpp image is
`sha256:612cb22b23690341a28551b1c3d3401e7dd27d30cc66ec02b002e1a75c002081`,
build 12977, commit `1579b0254`.

Each fixture runs ABBA: llama.cpp, Sandstone, Sandstone, llama.cpp.
Each process handles three requests, retaining the cold first request
separately and averaging requests two and three for the warm result.
The first prompt token changes between requests to prevent prefix reuse.
Input tokens match between engines, with cache reuse disabled and checked.
Temperature is zero, seed 42, normal EOS handling, maximum 256 new tokens.
Every request generates 256 tokens and 255 subsequent decode windows.

The native driver uses the existing C++ engine client and serving protocol.
Its source and commands are retained with the evidence; it invokes:

```sh
warm-native ENGINE TOKENS OUTPUT_PREFIX
```

The engine arguments are:

```sh
--model PACK --spec 1 --max-context 4096 --kv fp16 \
  --max-running 1 --prompt-cache 0
```

The llama.cpp arguments are:

```sh
llama-server --model GGUF --host 127.0.0.1 --port PORT \
  --ctx-size 4096 --parallel 1 --gpu-layers 99 --flash-attn on \
  --cache-type-k f16 --cache-type-v f16 --threads 8 --no-webui
```

## Warm decode

Measurements are milliseconds for 255 decode windows. Each entry is one
process's mean over its two warm requests. The long prompt has 1,954 input
tokens; conversation has 39 and prose 20.

| Fixture | A1 llama.cpp | B1 Sandstone | B2 Sandstone | A2 llama.cpp |
|---|---:|---:|---:|---:|
| Conversation | 10035.917 | 9947.100 | 9951.550 | 10059.289 |
| Prose | 10040.792 | 9951.700 | 9948.900 | 10063.532 |
| Long | 10117.215 | 10171.550 | 10181.700 | 10127.603 |

| Fixture | llama.cpp steps/s | Sandstone steps/s | Sandstone rate change |
|---|---:|---:|---:|
| Conversation | 25.3792 | 25.6299 | +0.988% |
| Prose | 25.3677 | 25.6274 | +1.024% |
| Long | 25.1916 | 25.0574 | -0.533% |

These are small observed differences from two processes per engine per
fixture. They do not establish a win across other prompt lengths or loads.

## Cold first requests

The first decode request in each fresh process is recorded separately,
in the same ABBA order and milliseconds for 255 windows:

| Fixture | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Conversation | 18949.552 | 9946.4 | 9944.3 | 19081.572 |
| Prose | 18871.666 | 9950.2 | 9944.8 | 19451.820 |
| Long | 19418.861 | 10170.8 | 10171.6 | 19132.595 |

The large llama.cpp first-use cost falls on subsequent requests. Its
precise cause has not been isolated. Keep those cold measurements separate
from steady throughput. Native `prefix_ms` excludes the last prompt token
and first-token selection, so it is not directly comparable to llama.cpp's
complete prompt time or to time to first token.

## Updated deployment

The normal engine builds with warnings treated as errors and SHA-256
`abf142d5c21c95c1c203126bbc7196932a3bca37f9294d210c2db228cdbb97c7`.
It reproduces the qualified 32-token greedy output and all 510 prefix
quality rows. This checks integration after the
[full 100-chunk paired quality gate](../precision/qwen38-27b.md#turing-nvfp4-block-products).

The API's actual running engine hash matches that binary. Health, one-slot
configuration, raw completion, streamed completion and chat checks pass.
Streamed and unstreamed raw output match the reference token sequence;
the stream finishes with one completion marker. Existing service settings
are retained. Windows execution remains unverified.

## Decode profile

CUPTI traces use the normal binary above and the same three-request native
driver, with the updated idle API resident. The profiler is loaded into the
engine child only. Both captures report zero dropped records, and all three
requests' token sequences match the corresponding uninstrumented warm run.
The profile takes the last 128 graph replays of each capture, validating
884 kernels and every matrix role count in each replay. This samples later
decode contexts, roughly 167 to 294 cells and 2,082 to 2,209 cells.

Times below are summed GPU kernel durations per step. They include tracing
overhead, can include overlapping work, and do not replace the uninstrumented
performance measurements above.

| Component | Short ms/step | Long ms/step |
|---|---:|---:|
| FFN gate/up and SwiGLU | 14.215 | 14.213 |
| FFN down and residual | 7.597 | 7.597 |
| GDN QKV, Z and output projections | 7.885 | 7.886 |
| FP8 vocabulary head | 3.249 | 3.257 |
| Attention projections | 2.357 | 2.394 |
| GDN recurrence and output normalization | 1.586 | 1.584 |
| RMS normalization | 1.036 | 1.036 |
| Q8 activation packing | 0.514 | 0.512 |
| Attention QK, softmax and PV | 0.312 | 1.028 |
| Attention split merge | 0.057 | 0.182 |
| Attention QK preparation | 0.074 | 0.074 |
| Other kernels | 0.043 | 0.043 |
| Total | 38.924 | 39.806 |

FFN products account for 56% of short-context kernel time; all matrix
products account for about 91%. Attention itself grows by 0.840 ms/step,
about 95% of the total 0.882 ms increase. Most of that attention increase
is in QK/softmax/PV; the split merge also grows. This identifies the
context-dependent cost inside Sandstone. It does not profile llama.cpp's
corresponding kernels or establish a hardware throughput ceiling.

## Attention optimization prototypes

Two prototypes retain each output's accumulation order. The first shares
the split-merge weights across output dimensions. The second also writes
zero probability fragments for unused attention rows and skips their
softmax calculation. Both remain outside the selected engine pending
wider performance and integration checks.

Fresh native ABBA runs use the long fixture and configuration above, with
the updated normal API idle throughout. Each value averages two warm
requests and counts 255 decode windows, in milliseconds:

| Candidate | A1 | B1 | B2 | A2 | Time reduction |
|---|---:|---:|---:|---:|---:|
| Shared merge | 10176.500 | 10157.750 | 10163.600 | 10178.150 | 0.164% |
| Shared merge and unused-row skip | 10177.700 | 10145.100 | 10151.650 | 10181.900 | 0.309% |

All three requests' token sequences match across all four processes in
each comparison. The shared merge matches frozen FP32 and gated BF16
hashes across 62 synthetic cases, including 64-split contexts and head
widths 128 and 256. Both candidates pass the existing attention checks
and reproduce its checked-output hash `3106278935c121f7`. Blackwell PTX
matches the baseline exactly when compiled from the same source path;
Blackwell runtime remains unverified.

The baseline engine is the qualified `d644eb43...` binary identified above.
Shared-merge engine SHA-256:
`dcd2a6866623cee9609105ae1aaae5c4c09a5b7219b09c8980f2e6ef37b43036`.
Combined attention engine SHA-256:
`4489fd21c2aee81a974db3f6f5e6d244e23619e120fc11e95ee433fa343104dc`.
These gains alone do not establish a long-context win over llama.cpp.

The retained `attention-prototypes-evidence.tar.xz` has SHA-256
`4ff028f21e04844b1475cf84f8b209d84665d31bd48bdad8077eb9083797eaba`.
Its 156 inputs verify against the locally retained copy. It includes both
complete candidate sources, build commands, frozen checks, raw ABBA
outputs, token comparisons, telemetry and Blackwell PTX evidence.
Peak sampled temperatures are 54.00 C and 54.72 C respectively, with no
sampled thermal slowdown at the 250 W limit.

## Rejected head experiment

An FP8 bit-decoder experiment preserves checked kernel hashes, all 256
greedy tokens and 510 quality rows. Its synthetic head benchmark improves
from about 3671 to 3489 microseconds, but the real engine gets slower:
ABBA decode milliseconds are 9941, 10013, 10009, 9942 for 255 windows.
The experiment is excluded from production. The disagreement between
synthetic and real-model timings has no confirmed cause.

## Evidence and next work

Raw warm comparison output, exact commands, input fixtures, source and
binary hashes, telemetry, deployment checks, negative experiment results
and both complete profiling captures are retained outside the source tree.
The collection excludes model data and private API configuration.
The retained `vector-comparison-evidence-v2.tar.xz` has SHA-256
`615cc4dbb386903bc16309d9faa9d2f42c032304ddd4b689a7f03181799fd890`.
Its complete input manifest verifies against the locally retained copy.

Owner agent: optimize attention QK/softmax/PV and merge while preserving
the checked arithmetic, then repeat parity, quality and matched performance
checks. FFN products remain the largest overall optimization opportunity.
Matching chat-reference coverage and Windows verification remain pending,
owner TBD.

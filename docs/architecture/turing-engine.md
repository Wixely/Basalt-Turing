# Turing engine

Status: 2026-12-07. Review: 2026-12-14. Implementation owner: agent.

The native engine builds for sm_75 on Linux with CMake 3.31.12, Ninja,
CUDA 13.0 and GCC 13, with project warnings treated as errors. Device
startup, CLI help and synthetic production model/session tests pass on
the RTX 8000. The real Qwen3.8-27B pack loads and generates text, with an
initial BF16-reference smoke check. Full quality validation and the speed
target remain pending; see [real-model checks](turing-model.md). Windows
execution remains unverified.

## Build selection

`cmake/target_arch.cmake` accepts one compute capability: 75, 120 or 121.
The Turing selection in `cmake/turing.cmake` uses the validated window
products, dense FP4/FP8 prefill, GDN and shared attention implementations.
It includes MMQ and its existing device and scratch management.

The first Turing build contains only `qwen35`. Routed experts are rejected
by the dense geometry check, and their Blackwell launch paths are omitted
from this build. Unused native MMVQ/Q8 screening and block-scaled product
modules are excluded. The Blackwell source selection remains in place.

Startup requires dense text inference, no drafter and an FP16 cache.
The model constructor rejects drafting, speculative windows wider than
one row, vision and quantized caches before allocating model state.
These refusals prevent unqualified paths from reaching device traps.

```sh
cmake -S . -B build-turing -G Ninja -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DBASALT_MODELS=qwen35 -DBUILD_TESTING=OFF -DWERROR=ON
cmake --build build-turing --parallel 8
cmake --build build-turing --target turing_native_session turing_exl3_parity turing_vision_primitives
build-turing/turing_native_session
build-turing/turing_exl3_parity
build-turing/turing_vision_primitives kernels
```

The inherited root test collection contains targets for other models and
unqualified kernels, so the Turing engine requires `BUILD_TESTING=OFF`.
The separate [component project](turing.md#build-and-check) runs its
registered parity tests. The native session and dependency checks above
are explicit targets in the engine build.

## Production session check

`turing_native_session` uses the real dense model constructor and session
API: one GDN layer and one attention layer, hidden width 5120, FFN width
17408, 48 GDN value heads, 24 attention query heads and four KV heads.
It reads three prompt tokens and makes four decode calls, including the
decode graph's later replays. All returned logits match a CPU reference
exactly, and the greedy token ids agree. Unsupported-option refusals pass.

The first case uses zero mixer/FFN outputs, distinct embedding rows and a
diagonal FP8 head. A second case gives each embedding two nonzero channels
and enables sparse FP8 gate, up and down projections in both FFNs. Its CPU
reference computes both RMS normalizations, SwiGLU, BF16 intermediate and
residual rounding, final normalization and the head. All decode logits
match exactly. The winning logit changes by five from its value with the
FFNs disabled, confirming that the test observes the FFN updates.

Both cases check allocation, embedding lookup, residual handling, logits
transfer, sampling and session sequencing. Mixer outputs remain zero;
active mixer arithmetic is covered by the separate layer-chain checks.
The fixture does not establish model quality, tokenizer behavior or
real-pack compatibility.

## Shared dependencies

The FP16 tensor-core lowering now lives in `half_mma.cuh`, shared by
attention, EXL3 and the vision primitives that the engine library links.
EXL3's dequantizer uses an unpadded 128-float row on Turing: the padded
layout needs 66,048 bytes, beyond its 64 KiB shared-memory limit.
This changes storage stride without changing the butterfly arithmetic.

The inherited EXL3 GPU tests pass all 11 bitrates and seven mixed-rate
pairs. Maximum grouped error against the double reference is 2.67e-6,
relative error 8.80e-7. Token placement checks are bitwise identical;
dequantized weights stay within the test's FP16 rounding bound. Shared
vision primitive tests also pass, including attention at several lengths.
At this stage full vision inference was disabled. The later
[GPU image check](turing-vision-gpu.md) enables the existing path with
FP16 and no drafting, with limited image qualification.

After the shared-helper changes, all 17 isolated component tests pass
again in 37.65 seconds. The changed attention, EXL3 and vision CUDA sources
also compile for sm_120, and the dense model/forward sources compile with
the sm_120 definition and warnings treated as errors. Blackwell runtime
parity remains unverified.

`nvcc --time` reports the following translation-unit totals in seconds.
These compiler measurements ran alongside validation; they are not a clean
whole-project build benchmark.

| Source | sm_75 | sm_120 |
|---|---:|---:|
| EXL3 | 6.733 | 5.930 |
| Vision primitives | 2.027 | 2.695 |
| Attention | 7.346 | 12.434 |

The native build and tests use the cached CUDA image with an explicit
native shell entrypoint and temporary containers removed on exit. CMake
comes from the [official binary distribution](https://cmake.org/download/),
checked against its SHA-256 list. Its retained native tools and modules
use 55 MiB. No global installation or deployment-service change was made.

## Remaining work

Read-only inspection of the installed 16.8 GB GGUF passes the native
reader's architecture and tensor-extent checks: 866 tensors, with no BF16
tensors. The engine rejects this file at the `.basalt` container header.
The Qwen adapter also requires BF16 embeddings and gate projections, and
Q8_0, NVFP4_PLANES or F8_E4M3 linear projections. Conversion must address
both the container and tensor representations. Inspection created no
second model copy and changed no existing model data.

The published native pack is downloaded and its checksum verified; see
[real-model checks](turing-model.md). Existing converter, quality-tool and
Python API serving permissions were granted on 2026-12-07. Model discovery,
completion and chat requests pass through the existing API server.

1. Owner: agent. Extend the completed real-pack loading and initial quality
   checks to full validation before claiming qualified model support.
2. Owner: agent. Improve decode performance and repeat matched ABBA engine
   measurements against Qwen with recorded revisions, requests, power and
   residency. The initial installed-Qwen baseline is faster.
3. Owner: user. Check cooling and chassis airflow: sustained generation
   reaches software thermal slowdown near 82 C. Re-run sustained benchmarks
   after this is resolved; see [NVFP4 lookup checks](turing-decode-table.md).

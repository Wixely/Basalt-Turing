# Turing backend

Sandstone loads the native Qwen3.8-27B pack and generates text on the
Quadro RTX 8000. The current build matches frozen wikitext quality rows
from the previous full BF16-reference check, and the updated API is running.
Matching chat-reference coverage remains pending.
The [comparison with MTP in both engines](turing-llama-mtp.md)
supersedes the earlier comparisons against non-speculative llama.cpp.
The qualified three-token MTP executable is selected in the API, with
raw, streamed and chat endpoint checks passing. The
[wider-window comparison](turing-wide-mtp.md) records shared head weights,
widths two through four, and the remaining llama.cpp MTP performance gaps.
The [image-plus-MTP check](turing-vision-mtp.md) measures a faster long
image answer on Turing's on-demand vision path.
See the [real-model checks](turing-model.md) for the initial loading work.
Implemented components include the shared
`basalt::kernels::wgemm` interface in `src/kernels/cuda/turing/window_gemm.cu`.
The shared GDN decode and FP16-cache attention kernels also build for Turing.
Q/K preparation, elementwise kernels and gate projections are also tested through
the isolated parity project. See the [engine checks](turing-engine.md) for
build commands, scope and remaining model validation.

## Matrix interface

The implementation reads the existing NVFP4 planes, E4M3, BF16 and Q8 planes
layouts. Activations and residuals retain their BF16 storage, with software
conversion and FP32 accumulation. It implements activation packing, RMS norm
packing, Q8 plane conversion, scalar and per-row scales, separate scale planes,
multiple products and the Store, Add, AddBf16 and SwiGLU epilogues.

Products retain each token's reduction order across window widths and token
positions. FP8 Store windows of two through four tokens share weight loads
within a warp. This path uses no tensor cores or split-K workspace.

NVFP4 prompt products also have a tensor-core implementation; see
[prompt matrices](turing-matrices.md) for layouts, checks and timings.

The selected NVFP4 main-model path converts weight planes to blocks in
place and packs activations as Q8_1 rows. Decode uses DP4a with fused
tensor scales, BF16 residual adds and gate/up/SwiGLU products; prompt
products use MMQ. The FP8 vocabulary head keeps the matrix interface
above, with [eight-wide loads](turing-head.md). Four warps cooperate on
each NVFP4 output row. See [vector fusion](turing-vector-fusions.md) and its linked
quality evidence. Weight preparation keeps one largest-matrix scratch
buffer and writes no second model pack.

The [four-bit experiments](turing-format-trials.md) compare that path with
MXFP4, integer weights and reversible scale compression. They also cover
the four-token decode loop, the signed E2M1 lookup and the effect of
system-prompt reuse on time to first token.

## Recurrent block

`src/kernels/cuda/gdn_window.cu` reuses its split recurrence on Turing, with a
separate output-normalization launch. `shared_copy.cuh` supplies synchronous
copies where asynchronous shared-memory copies are unavailable. The Blackwell
build retains asynchronous copies and cluster launches.

The port covers convolution, SiLU, Q/K L2 normalization, alpha/beta gates,
the delta-rule recurrence, gated RMS normalization, BF16 and Q8_1 output, and
state/history output for commit. Segmented calls use device tables with
independent sequence states and optional destination offsets. A single-row
segment can update its recurrent state in place while leaving convolution
history for the existing commit operation.

The public chain entry accepts up to 16 rows. Tree verification is not enabled
through that entry on Turing. Qwen3.8-27B has qualified
[MTP widths two through four](turing-wide-mtp.md) with an FP16 cache;
head-partitioned inference and other drafting modes remain unvalidated.

## Attention

The shared attention implementation lowers each FP16 `m16n8k16` operation to
two `m16n8k8` operations on Turing. Decode retains the existing split-key
softmax merge, grouped-query layout and FP32 accumulation. The FP16-cache
prompt path uses three warps and 48 query/head rows per tile to fit its shared
memory allocation. Blackwell keeps the original instructions and tile size.

The validated path uses FP16 K/V storage. It includes causal masking, the
optional BF16 gated output, pooled cell strides, cache buffers split between
two memory regions, host and device segment tables, and device positions read
by captured graphs. Other head geometries remain unvalidated. The optional
[INT8 cache](../precision/turing-int8-cache.md) now supports prompt and
decode at the qualified geometry; FP16 remains the default.

## Preparation and projections

The shared dense operations now compile for Turing. Q/K preparation retains
Q/K RMS normalization, RoPE, YaRN scaling, FP16 cache writes and BF16 input
handling. Turing projections in `turing/dense_projections.cu` accumulate BF16
weights against FP32 or BF16 activations in FP32, with one warp per output.
The paired projection fuses the GDN softplus and sigmoid gates. Its reduction
order is independent of chunk size and token offset. Blackwell keeps its
TF32 and cluster implementations.

The shared `gdn_gates.cu` contains the existing standalone gate calculation
and warmup entry, extracted from the Blackwell prompt implementation without
changing their arithmetic. The Turing prompt recurrence now has a separate implementation; see
[recurrent prefill](turing-prefill.md) for its precision contract and checks.
## Build and check

The isolated project requires CMake 3.24+, a C++20 compiler and a CUDA toolkit
that supports `sm_75`. It does not execute Python or Node.js:

```sh
cmake -S tests/kernels/turing -B build-turing -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-turing --config Release
ctest --test-dir build-turing -C Release --output-on-failure
```

The executable returns 77 without an RTX 8000-compatible compute capability
7.5 device. CTest treats that result as a skip. The same sources can be built
directly; this route was tested with CUDA 13.0 and GCC 13:

```sh
nvcc -std=c++20 -O3 -arch=sm_75 -Iinclude --time build-turing/compile.csv \
  src/kernels/cuda/turing/window_gemm.cu \
  tests/kernels/turing/window_parity.cu -o build-turing/turing_window_parity
build-turing/turing_window_parity
build-turing/turing_window_parity --bench
```

The recurrent test has a corresponding direct build:

```sh
nvcc -std=c++20 -O3 -arch=sm_75 -DBASALT_CUDA_CC=75 -Iinclude \
  tests/kernels/turing/gdn_parity.cu src/kernels/cuda/gdn_window.cu \
  src/kernels/cuda/gdn_commit.cu -o build-turing/turing_gdn_parity
build-turing/turing_gdn_parity
build-turing/turing_gdn_parity --bench
```

The attention test builds directly as follows:

```sh
nvcc -std=c++20 -O3 -arch=sm_75 -DBASALT_CUDA_CC=75 -Iinclude \
  tests/kernels/turing/attention_parity.cu src/kernels/cuda/gqa_attn.cu \
  -o build-turing/turing_attention_parity
build-turing/turing_attention_parity
build-turing/turing_attention_parity --bench
```

Preparation and dense checks reuse the upstream CPU-reference suites:

```sh
nvcc -std=c++20 -O3 -arch=sm_75 -DBASALT_CUDA_CC=75 -Iinclude \
  tests/kernels/gqa_attn_parity.cpp src/kernels/cuda/dense_ops.cu \
  src/kernels/cuda/turing/dense_projections.cu src/kernels/cuda/gqa_attn.cu \
  -o build-turing/turing_prepare_parity
build-turing/turing_prepare_parity --prepare-only
nvcc -std=c++20 -O3 -arch=sm_75 -DBASALT_CUDA_CC=75 -Iinclude \
  tests/kernels/dense_ops_parity.cpp src/kernels/cuda/dense_ops.cu \
  src/kernels/cuda/turing/dense_projections.cu src/kernels/cuda/gdn_gates.cu \
  src/kernels/cuda/gqa_attn.cu -o build-turing/turing_dense_parity
build-turing/turing_dense_parity
```
Create `build-turing` before the direct compiler command. The isolated CMake configure, build and all 17 registered tests pass on Linux with CMake 3.31.12, CUDA 13.0 and GCC 13. Windows verification remains pending.

## Target checks

On 2026-12-07, the direct compiler build and parity executable passed on a
Quadro RTX 8000 at a 250 W power limit. The tests cover all four formats,
epilogues, padded strides, multiple matrices with different weights, leading
rows with separate scales, activation packing, both RMS norm inputs and Q8
plane conversion. Window widths include 1, 2, 8, 16, 33 and 65, with bitwise
checks after moving the same activation row to another position.

The NVFP4 tests also use 17408 by 5120 and 5120 by 17408 matrices; the E4M3
test uses 1024 by 5120. Large-shape CPU checks sample output rows, while the
small shapes check every output. References dequantize on the CPU and
accumulate in double precision. This is synthetic kernel evidence, not a
model-quality evaluation. Parity with the Blackwell kernel has not been run.
The recorded maximum absolute error is 0.165530141 and maximum relative error
is 0.000856164384 across the double-reference checks, including the added
192-column remainder cases. The synthetic tests
include large intermediate magnitudes; these aggregate errors are not
model-quality thresholds.

The [decode product checks](turing-decode.md) record the current NVFP4
unrolling change, frozen-output parity and ABBA matrix measurements at
250 W. They exclude activation packing and do not establish end-to-end
throughput or an improvement over another inference engine.

The recurrent tests passed at width 5120, 16 key heads, 48 value heads and
state width 128, for both sigmoid and SiLU output gates. Chain widths 1, 2, 4,
8 and 16 match their full-window prefixes bit for bit. Segmented and split
segmented calls match bit for bit, including moving the same sequence from
a later batch row to a standalone call. Source state remains untouched unless
the tested in-place update is requested. State/history output matches the
existing GPU commit operation bit for bit.

Maximum errors against a separate CPU reference with double accumulation:

| Recurrent operation | Absolute | Relative |
| --- | ---: | ---: |
| Convolution and Q/K normalization | 8.22e-8 | 0.0119 |
| Alpha/beta gates | 1.24e-7 | 1.62e-7 |
| Gated output | 4.28e-7 | 0.0814 |
| State/history commit | 2.04e-8 | 0.1247 |

The larger relative errors occur near zero. Checks use an absolute tolerance
of 2e-6 plus 2e-5 times the reference magnitude. They check every state and
output element at this geometry. The Blackwell source path compiles for
`sm_120`; runtime parity on Blackwell hardware remains unverified. Extracted
Blackwell machine code differs in the refactored normalization kernel, so
compilation does not establish a frozen-code match.

Q8_1 checks cover packed scale and sum fields, quantized codes, window-prefix
identity and zero outputs. Codes agree with CPU rounding except for a maximum
one-code difference at checked half-integer boundaries. The maximum stored-sum
error against double accumulation was 0.00150, including FP16 storage rounding.

A short recurrent-block microbenchmark measured 29.0 to 29.2 microseconds per
single-row call at 250 W. Its 155 to 156 GB/s figure counts logical input reads once; duplicate
loads, cache reuse and output traffic are not included. It is not measured DRAM
bandwidth. Eight repeated calls use the same synthetic state and weights, so
this result is not a cold model-layer or end-to-end inference measurement.

Attention tests pass with 24 query heads, four KV heads and head width 256.
Decode and prompt windows of 1, 2, 8 and 16 rows retain their prefix bits.
Moving a sequence between a batch and a standalone call also preserves its
decode output bits. Pooled strides and split cache buffers match their compact
equivalents bit for bit. Device batch tables match host tables, and a captured
graph reads updated positions without recapture.

The tests cover cell counts on both sides of 32-cell boundaries, the first
and last cache cells, zero queries and queries scaled by eight. Across these
checks, maximum absolute errors against double accumulation are 0.000229 for
decode and 0.000655 for prompt attention. Relative errors with a 0.01
denominator floor are at most 0.0156 and 0.0188. The tolerances are the inherited
1e-3 decode and 5e-3 prompt absolute limits, including FP16 arithmetic.
These are kernel checks, not a model-quality evaluation.

At a 250 W limit, a short 8192-cell microbenchmark measured 176.8 microseconds
for one decode row and 1691.1 microseconds for 16 prompt rows. Logical K/V
traffic rates were 189.8 and 39.7 GB/s. Prompt traffic counts the cache twice
for its two query tiles. Eight calls rotate two cache copies larger than L2,
after one warmup; clocks are not locked. These figures do not establish
end-to-end throughput or a comparison with another inference engine.
Both architecture builds pass with compiler warnings treated as errors.
The attention translation unit's compiler phases total 7.1 seconds for Turing
and 12.2 seconds for Blackwell on the build host, excluding test compilation.
Blackwell runtime parity remains unverified.

Preparation checks also pass on the RTX 8000. Against the CPU references,
maximum absolute Q error is 5.78e-7 and FP16 K error is 0.00151, including
storage rounding. Plain and YaRN RoPE pass. The inherited NVFP4 preparation
checks also pass, with identical row codes and scales across moved windows;
this does not validate quantized attention itself.

The upstream dense suite passes, including RMS normalization, SwiGLU, FP32
row products and fused GDN projections. Projection maximum absolute errors
are 1.48e-6 for row products, 2.37e-6 for gates and 4.10e-7 for beta. Additional
BF16 input checks cover both 32 and 48 value heads against double references;
maximum gate error is 8.18e-7 and beta error is 1.35e-7. Windows of 1, 2, 8 and
16 rows preserve output bits after relocation. Other drafter operations in
the reused dense suite pass too. Model-level drafting qualification is
limited to the two-token MTP configuration linked above.

The inherited 200-call, cache-warm benchmark measured about 1.32 ms for a
2048-row fused projection and 2.01 to 2.10 ms for projection plus separate
gates. These timings use synthetic inputs and do not establish end-to-end
performance. Modified dense and extracted gate sources compile for `sm_75`
and `sm_120` with warnings treated as errors. The remaining Blackwell prompt
source also compiles for `sm_120`; Blackwell runtime parity is unverified.
## Remaining work

Owner: implementation agent. Review: 2026-12-15.

1. Owner TBD: follow the [MTP comparison](turing-llama-mtp.md), evaluate
   larger MTP verification windows and measure both engines at 256K.
2. Owner TBD: obtain a matching chat-suite reference and run that paired
   suite. The completed 100-chunk wikitext check does not cover it.
3. Owner TBD: verify the Windows CUDA 13 build and execution. Current runtime
   evidence covers Linux on the RTX 8000.
4. Owner agent: extend recurrent checks to other widths before claiming them.
   Drafting modes beyond FP16 two-token MTP remain unvalidated here. The
   [GPU vision check](turing-vision-gpu.md) covers one image with FP16 and
   no drafting; broader image quality remains pending.

Use temporary containers with `--rm`, reuse cached toolchains, and retain
measurements outside the source tree. Preserve existing model files and
unrelated containers, images, caches, volumes and rollback data.

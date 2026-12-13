# Turing recurrent prefill

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

`src/kernels/cuda/turing/gdn_prompt.cu` implements the shared prompt recurrence
API for state width 128, 16 key heads and 32 or 48 value heads. It accepts FP32
or BF16 projections, applies the four-tap convolution and SiLU, normalizes Q/K
and rounds them to BF16, then updates the FP32 state and convolution history.
The raw recurrence output uses BF16 storage. The inherited Blackwell chunked
implementation remains separate.

Both implementations call `gdn_prompt_output.cu` for gated RMS normalization
and FP32, FP16, BF16, E4M3 or signed INT8 output. The shared code retains the
existing rounding and output precedence. INT8 quantization reads values
rounded to FP16; BF16 output reports its stored row maximum.

The Turing recurrence processes tokens in order with four blocks per value
head. Each thread holds 32 FP32 state entries. Preparation uses a temporary
FP32 row buffer of `T * (32 + value_heads) * 128` elements. For 48 value heads,
this needs 40 MiB at 1024 tokens and 1.25 GiB at 32768 tokens. It allocates no
memory inside the API and supports non-default streams and CUDA graphs.

## Verification

The isolated `turing_prompt_parity` target passed on the RTX 8000 with CUDA
13.0 and GCC 13, with compiler warnings treated as errors. It checks both head
counts and input formats, sigmoid and SiLU output gates, strong and weak
decays, zero inputs, raw-only output, graph capture and streams. Splitting
prompts into windows of 1, 2, 8, 16, 33 and 65 rows preserves raw output,
normalized output, state and history bits. Cases use 37 rows and a 257-row
BF16 case with 48 value heads.

Preparation is compared with double-precision convolution and normalization,
including the specified BF16 rounding. Small arithmetic differences can cross
BF16 rounding boundaries; the check allows two rounding steps. The largest
observed preparation difference is 0.001953125. Recurrence arithmetic is
checked independently in double precision using the prepared activations;
its maximum state error is 2.49e-6 and raw output error, including BF16 storage,
is 5.62e-5. Normalization is checked against double precision from stored raw
outputs, and quantized outputs against their storage error bounds.

INT8 relative error reaches one for small values rounded to zero. E4M3 zero
outputs may retain a sign bit after a SiLU gate. Neither is a nonfinite output.
These are kernel checks; model-level quality remains unverified.

The Turing recurrence translation unit's compiler phases total 1.34 seconds.
The shared output unit totals 2.16 seconds for `sm_75` and 2.11 seconds for
`sm_120`. The modified Blackwell prompt source also compiles. Blackwell runtime
parity and a frozen output match have not been verified.

## Timings

At a 250 W limit, eight calls after one warmup gave these median times for
48 value heads and BF16 input, including preparation, recurrence, history and
BF16 output normalization. State resets occur outside the timed interval.
Inputs and weights are synthetic and reused; clocks are not locked.

| Rows | Time | Workspace |
| ---: | ---: | ---: |
| 1 | 24.7 microseconds | 0.039 MiB |
| 16 | 52.0 microseconds | 0.625 MiB |
| 256 | 531.7 microseconds | 10 MiB |
| 1024 | 2041.9 microseconds | 40 MiB |

The 1024-row case represents 2.37 TFLOP/s counting three state matrix products,
excluding decay, convolution, normalization and packing arithmetic. These
figures do not establish full-model throughput or a comparison with Qwen.
The unchanged decode recurrence measured 29.15 microseconds for one row at
250 W in the same session.

The existing isolated CMake project includes this target. Direct builds and the isolated CMake build/CTest pass on Linux:

```sh
nvcc -std=c++20 -O3 -arch=sm_75 -DBASALT_CUDA_CC=75 -Iinclude \
  tests/kernels/turing/prompt_parity.cu \
  src/kernels/cuda/turing/gdn_prompt.cu src/kernels/cuda/gdn_prompt_output.cu \
  -o build-turing/turing_prompt_parity
build-turing/turing_prompt_parity
build-turing/turing_prompt_parity --bench
```

NVFP4 prompt matrix products are now implemented; see [matrix checks](turing-matrices.md).

The [FP8 prompt interface](turing-fp8.md) is also implemented and checked.

The layer chains and a [native engine session](turing-engine.md) now pass.
Next: load a native model, evaluate quality and run matched Qwen benchmarks.

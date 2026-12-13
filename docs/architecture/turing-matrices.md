# Turing prompt matrix products

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

`src/kernels/cuda/turing/fp4_dense.cu` implements the shared NVFP4 prompt
matrix interface. It reads the existing weight and activation planes without
converting or expanding a model on disk. A block computes 32 weight rows by
32 tokens, loading 64 values of K at a time. FP16 tensor-core products
accumulate in FP32. An E2M1 value multiplied by its E4M3 block scale fits
exactly in FP16, so this staging adds no input rounding for finite scales.

The interface includes FP32 store/add, BF16 store/add and fused SwiGLU with
the maximum stored magnitude per row. Token and matrix scales are applied
after accumulation, with separate rounded multiplies and adds. No global
workspace is allocated by a product.

`src/prefill/fp4_quantize.cu` contains the existing activation quantizer,
extracted from the Blackwell product implementation. Turing substitutes
software nearest-even E2M1 conversion for the unavailable instruction.
Blackwell keeps the original conversion and product implementation. The
conversion helpers are shared with the Turing decode matrix implementation.

## Checks

The direct CUDA 13.0/GCC 13 builds pass with warnings treated as errors.
Both modified Blackwell units compile for `compute_120a`/`sm_120a`, as their
architecture-specific instructions require. Blackwell runtime parity and
frozen output identity remain unverified.

On the RTX 8000, the inherited dense FP4 test passes at 512 by 1280 with
1100 tokens, against a CPU double reference over the quantized values.
Maximum product error divided by the absolute product sum is 6.55e-8;
the corresponding Add error is 5.78e-8. Rows match bitwise at 1, 1000 and
1100 tokens. RMS quantization matches quantization of its normalized rows,
and SwiGLU's stored maxima reproduce ordinary quantization bit for bit.

Additional tests cover all outputs of a 128 by 256 matrix and sampled
outputs at the 17408 by 5120 and 5120 by 17408 MLP dimensions. They check
all epilogues, padded output strides, maxima, FP4 conversion ties and their
adjacent floats, signed zero, saturation, graph capture and a non-default
stream. FP32 and BF16 input RMS quantizers agree on codes and scales; the
FP32 normalized values differ from double accumulation by at most 6.71e-7.
Zero RMS input produces zero codes, scales and normalized rows.

Product and SwiGLU outputs retain their bits across relocated windows of
1, 2, 8, 16, 33 and 65 tokens. Maximum absolute FP32 product error is
6.34e-6 across the additional checks. BF16 epilogue relative errors, with
a 0.01 denominator floor, are below 0.0039. Synthetic SwiGLU outputs have
large magnitudes: their maximum absolute error is 52.83 despite that small
relative error. These numbers include BF16 storage rounding and do not
measure model quality.

The isolated CMake project includes `turing_fp4_parity` and
`turing_fp4_edges`. Direct builds and the isolated CMake build/CTest pass on Linux. The product unit's compiler phases
total 1.41 seconds; the shared quantizer totals 1.52 seconds for Turing and
1.51 seconds for Blackwell. The remaining Blackwell product unit totals
2.90 seconds.

## Timings and remaining work

At a 250 W limit, eight calls after one SwiGLU warmup measured a median
5213.9 microseconds for 16 tokens and 33040.2 microseconds for 256 tokens
at 17408 weight rows by 5120 values. Counting the two matrix products gives
1.09 and 2.76 TFLOP/s. These timings include the fused epilogue and maxima,
exclude activation quantization, reuse synthetic weights and activations,
and use unlocked clocks. They establish an initial performance baseline;
they do not establish a Qwen win or full-model throughput.

The shared conversion extraction also passes the existing decode matrix
suite. Its one-token 17408 by 5120 NVFP4 benchmark measured 537.4 microseconds
at 250 W, rotating two weight copies larger than L2.

The [FP8 prompt interface](turing-fp8.md) is also implemented and checked.

Next: validate the full dense layer chain,
and profile and improve these products before comparing complete inference.
Main-engine selection, native packs, greedy checks, quality evaluation and
matched Qwen measurements remain pending.

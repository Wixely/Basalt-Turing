# Turing FP8 prompt products

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

`src/kernels/cuda/turing/fp8_gemm.cu` implements the shared FP8 prompt matrix
interface, including up to three matrices with independent outputs, strides
and scales in one launch. A null matrix scale means one. The implementation
supports FP32 and BF16 store/add epilogues and accepts the existing E4M3
activation plane layout.

It shares the 32-row by 32-token tile and FP32 accumulation code with the
NVFP4 implementation through `turing_tile.cuh`. Finite E4M3 values widen
exactly to FP16 for tensor-core multiplication. FP8 applies the token scale
to the accumulator, then the matrix scale, with separately rounded
multiplies; NVFP4 retains its grouped scale multiplication. Each format has
its own decoder. A product allocates no global workspace.

The activation quantizer is extracted into `src/prefill/fp8_quantize.cu`.
It preserves the existing RMS normalization, BF16 input/output handling,
per-token scales, E4M3 rounding and guards for tiny inputs. The Blackwell
product remains separate and uses the same activation layout API.

## Checks

The inherited FP8 suite passes on the RTX 8000, including the CPU rounding
reference, double accumulation over the codes, FP32 residual adds, segmented
products, normalized rows and tiny normal inputs. Rows retain their bits
between 130- and 300-token calls. Its maximum product error divided by the
sum of absolute products is 1.59e-6, below the inherited 1e-5 limit.

Additional checks cover all outputs of a 128 by 64 matrix with 65 tokens,
and sampled outputs at 10240 by 5120 and 5120 by 17408. They exercise BF16
store/add, padded strides, unity matrix scales, BF16 RMS input, zero input,
segmented BF16 outputs, graph capture and a non-default stream. Output bits
remain unchanged across relocated windows of 1, 2, 8, 16, 33 and 65 tokens.
The FP32 and BF16 RMS input forms produce the same activation codes and
scales; normalized FP32 rows differ from double accumulation by at most
5.12e-7 across these cases.

The largest sampled FP32 product error is 0.02887, with maximum error divided
by the absolute product sum of 1.63e-6. Pointwise relative error, using a 0.01
denominator floor, reaches 0.00580 where terms cancel. BF16 output error,
including storage rounding and accumulation error, reaches 3.434 absolute
and 0.00465 relative with that floor. These synthetic checks do not establish
model-quality parity. Greedy generation, KLD and perplexity remain unverified.

The shared-tile extraction also passes the NVFP4 CPU-reference, epilogue,
window, graph and stride checks. No frozen Blackwell runtime output has been
compared. Both changed Blackwell units compile for `compute_120a`/`sm_120a`.

The isolated CMake project includes `turing_fp8_parity` and
`turing_fp8_edges`. Direct CUDA 13.0/GCC 13 builds and target execution were
tested with warnings treated as errors; the isolated CMake build/CTest also passes on Linux. Compiler phases total 1.40 seconds for the Turing product and
1.40 seconds for its quantizer. The Blackwell quantizer and remaining product
total 1.37 and 1.90 seconds. The refactored NVFP4 product totals 1.38 seconds.

## Timings and remaining work

At a 250 W limit, a 10240 by 5120 projection to BF16 measured median times
of 1405.2 microseconds for 16 tokens and 11251.7 microseconds for 256 tokens,
or 1.19 and 2.39 TFLOP/s counting the matrix product. Each measurement uses
eight calls after one warmup, synthetic reused weights and activations, and
unlocked clocks. Activation quantization is outside the timed interval.
These are initial kernel timings, not complete inference measurements.

The unchanged decode matrix benchmark measured 551.0 microseconds for one
17408 by 5120 NVFP4 product at 250 W in the same session, rotating two weight
copies larger than L2. This does not constitute a matched ABBA comparison.

The layer chains and a [native engine session](turing-engine.md) now pass.
Next: load a native model, evaluate quality and compare complete inference
against Qwen. Performance improvements remain pending.

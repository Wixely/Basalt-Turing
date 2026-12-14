# Turing MMQ

Status: 2026-12-07. Review: 2026-12-14. Implementation owner: agent.

The shared MMQ implementation builds and passes its isolated tests on the
RTX 8000. It retains the existing activation quantizer, weight loaders,
shared-memory layouts, tile selection, stream-K reduction and scratch pool.
The integer matrix interface lowers a 16x8x16 tile to two 8x8x16 instructions,
and a 16x8x32 tile to four. Register fragments follow NVIDIA's
[PTX integer MMA layouts](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-8816).
The inherited instructions remain selected for newer targets.

MMQ uses ordinary shared-memory loads; no asynchronous-copy replacement was
needed. Its component guard now accepts compute capability 7.5. The main
engine links this backend; the tested NVFP4 pack uses separate prompt
and window products. See
[engine checks](turing-engine.md). Two header functions are explicitly inline so
unused helpers do not fail the isolated build's warning checks.

## Checks

The isolated CMake project links the production MMQ implementation, CPU
dequantizers, device properties and platform library. Native CMake, Ninja,
GCC 13 and CUDA 13 build it with warnings treated as errors.

- `turing_mmq_mma` checks both tile sizes with random signed-byte inputs
  spanning -128 to 127, nonzero integer accumulators and one or seven accumulations.
  All 131,584 output comparisons match the integer CPU reference exactly.
- The inherited `prefill_mmq_tiles_test` checks all 20 formats: 1,280 cases,
  each with contiguous and separate expert pointers. These cover every
  selectable tile width, 200- and 256-row weights, empty experts, split-work
  fixups and output sentinels. All pass against double-precision products
  of dequantized weights and the original FP32 inputs. Maximum relative RMS
  is 0.00617, including the inherited activation quantization.
- `turing_mmq_dense` checks Q4_K, Q6_K, Q8_0 and NVFP4 at 17408x5120 and 5120x17408,
  with 17 rows. CPU references sample nine weight rows for every token.
  Full output checks cover prefixes of 1, 2, 8, 16 and 17 rows, reversed
  destination indices, moving a token to the final input position, a zero
  input row, padded output strides and graph replay on a non-default stream.
  Prefixes, relocation and graph replay preserve the checked output bits.

Against a reference using the actual activation codes and the inherited
scale/minimum roundings, the dense checks have maximum absolute error
0.0000200 and relative RMS at most 3.82e-7. Against dequantized weights and
the original inputs, Q4_K, Q6_K and Q8_0 have relative RMS of 0.00501 to 0.00594.

Q4_K deserves a separate comparison: its weight scale/minimum products and
activation sums round to FP16. A reference that dequantizes the original
weights and activation codes without those extra roundings differs by up
to 0.02661, relative RMS 0.000944. Reproducing the inherited roundings
reduces that discrepancy to the FP32 accumulation error above. Q6_K and
Q8_0 do not use that FP16 minimum term. These operation checks do not prove
full-model quality.

The full 17-test isolated suite passes in 37.05 seconds. The final dense
test, strengthened with token relocation and a single-row timing, passes
its targeted CTest rerun. Windows execution remains unverified.

## Measurements

These are synthetic matrix products on the RTX 8000 at a 250 W power limit,
with unlocked clocks. Each timing averages ten warmed calls using CUDA
events. Activation quantization is outside timing; stream-K fixups are
inside. Logical bandwidth counts one weight matrix per call and does not
measure physical traffic or extra scratch accesses.

| Format | Matrix | One row, us | Logical GB/s | 17 rows, us | Logical TFLOP/s |
|---|---|---:|---:|---:|---:|
| Q4_K | 17408x5120 | 176.330 | 284.326 | 229.120 | 13.226 |
| Q4_K | 5120x17408 | 171.571 | 292.211 | 220.285 | 13.757 |
| Q6_K | 17408x5120 | 213.610 | 342.277 | 298.915 | 10.138 |
| Q6_K | 5120x17408 | 215.184 | 339.772 | 294.298 | 10.297 |
| Q8_0 | 17408x5120 | 229.962 | 411.806 | 273.344 | 11.086 |
| Q8_0 | 5120x17408 | 238.086 | 397.753 | 292.054 | 10.376 |

The Q4_K translation unit takes 8.15 seconds for sm_75 and 7.96 seconds for
sm_120 according to `nvcc --time`. A frozen integer-fragment probe compiled
for sm_120 produces identical PTX with the baseline and changed headers.
The complete Q4_K MMQ instance also compiles for sm_120. Blackwell runtime
parity and end-to-end performance remain unverified.

The [real-model checks](turing-model.md) cover native-pack loading, text
generation and initial quality validation. These MMQ matrix timings do
not establish an inference speedup.

## NVFP4 dense extension

The dense fixture now covers NVFP4 at both model dimensions. A separate
probe using the same fixture first checks NVFP4 alone; the expanded
registered target subsequently passes all four formats in 28.73 s.
The selected scalar backend's earlier 19-test suite passes in 39.20 s;
the expanded MMQ target is then rebuilt and checked separately.

NVFP4 maximum absolute errors against products of the actual Q8 activation
codes are 7.19232e-6 and 1.21012e-5, with relative RMS of 2.28e-7 and
3.05e-7. Against the original FP32 inputs, relative RMS is 0.00493 and
0.00553. Prefix, relocation and graph replay errors are zero; padding
and zero-input checks pass. These are operation checks, not model quality.

The standalone probe at the same 250 W limit, with unlocked clocks and
an idle API engine resident, gives the following diagnostic timings.
It uses the existing ten-call CUDA-event fixture, one warmed weight
matrix larger than L2, and excludes activation quantization.

| Format | Matrix | One row, us | Logical GB/s | 17 rows, us |
|---|---|---:|---:|---:|
| NVFP4 | 17408x5120 | 175.702 | 285.341 | 286.573 |
| NVFP4 | 5120x17408 | 176.886 | 283.431 | 279.507 |

The registered target later measures 175.059 and 177.040 us for one row.
These are not matched ABBA comparisons with the scalar window product,
and they do not establish an engine speedup.

Owner agent: prototype the existing NVFP4 MMQ path in the real engine,
converting GPU weight planes to its block layout without another disk
model copy. It quantizes activations differently from the selected BF16
window path, so complete-engine measurements and the paired BF16-reference
quality suite are required before selection. Preserve the Blackwell path.
The installed llama.cpp engine remains the comparison target.

The [engine experiment](turing-mmq-engine.md) now measures this block
layout in complete inference. Its initial quality slice is encouraging;
the numerically different path remains outside the selected build.

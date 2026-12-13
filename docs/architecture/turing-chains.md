# Turing dense chain checks

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

The production prompt layer loop now calls `prompt_ffn_fp4` or
`prompt_ffn_fp8` for its homogeneous dense FFN path. These shared functions
contain the existing call sequence: normalize and quantize the BF16 residual,
compute gate/up projections and SwiGLU, quantize the result, and apply the
down projection with a BF16 residual add. Routed experts and mixed matrix
formats retain their existing paths.

The functions take device matrix views and caller-owned scratch buffers.
They name no model or target architecture. The isolated Turing test links
the production functions against the Turing kernel implementations, while
the main build continues to select the inherited Blackwell implementations.
Its architecture guards remain intact.

## Verification

`turing_ffn_chain` passes on the RTX 8000 at hidden width 5120, FFN width
17408 and 17 tokens for both NVFP4 and FP8. Each weight row has one signed
nonzero entry at a mapped input channel. Inputs have random signs and two
BF16 magnitudes. This makes an independent CPU oracle practical at the full
matrix dimensions: it evaluates RMS normalization in double precision,
implements the quantization rules, applies the sparse projections, and
follows the intermediate storage and residual rounding contracts.

All 87040 final BF16 residual values match the CPU oracle's bits in each
case. The test allows one BF16 code of difference at rounding boundaries;
the observed maximum is zero. Splits of 1, 2, 8, 16 and 33 tokens reproduce
the full-call output bit for bit. Non-default stream execution and graph
capture/replay also match. Fixture uploads are explicitly completed before
the non-blocking stream reads them.

The changed production `forward.cpp` compiles with warnings treated as
errors for both target definitions. The integration executable also links
against the Blackwell product and quantizer objects. Blackwell execution,
frozen output identity and real model loading remain unverified. The
[native engine build and synthetic session](turing-engine.md) now pass on
Linux, as do the isolated CMake configure, build and CTest.

Eight repeated chain calls at a 250 W limit measured medians of 7296.9
microseconds for NVFP4 and 6680.6 microseconds for FP8. Input resets are
outside the timed interval. These sparse fixtures reduce switching activity;
their timings do not represent random-weight or complete-model throughput.
Clocks are not locked. The tests do not establish model-quality parity or a
comparison with Qwen.

## Recurrent mixer

The production prompt layer loop also calls shared `prompt_gdn_fp4` and
`prompt_gdn_fp8` functions. They preserve its normalization and BF16 QKV/Z
projections, fused alpha/beta projection, convolution and recurrence,
gated output normalization, output quantization and BF16 residual add.
`PromptMatrix` is shared by the FFN and recurrent mixer interfaces.

`turing_gdn_chain` passes at hidden width 5120, state width 128, 16 key heads,
48 value heads and 17 tokens for both formats and both sigmoid and SiLU
output gates. Sparse projection matrices and nonzero initial state/history
exercise the full production chain. CPU checks validate normalized inputs,
projection values, gate equations and convolution preparation. The state
oracle accumulates in double precision from the checked prepared values and
gates; maximum state error is 2.73e-9, and raw output error including BF16
storage is 7.61e-6.

Closing normalization is checked from stored raw outputs. NVFP4 activation
packing matches the CPU quantization of stored BF16 norm outputs bit for
bit, including row scales and stored maxima. FP8 decoded values satisfy
the quantization error bound; pointwise relative error reaches 0.05883,
including E4M3 rounding. The final sparse output projection and residual
add match the CPU result on the actual packed activations bit for bit.
These are staged kernel and connectivity checks, not a model-quality test.

Residual output, recurrent state and convolution history are bitwise
unchanged when the same prompt is split into windows of 1, 2, 8, 16 and
33 rows. Graph replay on a non-default stream preserves all three. The
FFN test passes after sharing its sparse fixture code. The changed layer
loop compiles for both target definitions, and the recurrent chain links
against the Blackwell implementations. Blackwell execution remains
unverified.

At 250 W, eight-call medians range from 3317.3 to 4272.4 microseconds for
NVFP4 and 3135.8 to 3171.2 microseconds for FP8 in these sparse 17-row
fixtures. The first NVFP4 case is slower in both activation orders; reversing
order moves the slowdown to the other activation. Clock/cache warmup is a
possible cause, but it has not been isolated. Clocks are unlocked, and these
short, order-sensitive timings do not establish an activation or engine
performance comparison.
## Attention mixer

The production layer loop uses shared attention preparation and finish
functions for NVFP4 and FP8. Preparation applies the input norm, Q/K/V
projections, per-head norms, RoPE and cache writes. Finish applies the
output gate, quantization and residual projection. The existing cache
staging and attention dispatch stay in the layer loop.

`turing_attn_chain` passes with hidden width 5120, 24 query heads, four KV
heads, head width 256, 17 tokens and five existing cache cells. Sparse
projection matrices permit CPU checks of projections and RMS/RoPE values.
Attention is compared with double-precision causal softmax on the prepared
queries and stored cache values; maximum absolute error is 0.000121.
The cache's previous cells remain unchanged, and the cache-only path
produces the same new K/V cells without changing the residual.

Gate and output packing checks include the BF16 and E4M3 storage bounds.
The final sparse projection and residual add match a CPU reference on the
actual packed values bit for bit. Prompt splits of 1, 2, 8, 16 and 33 rows
preserve residual and cache bits. Graph replay and non-default streams pass,
including the production alias between FP32 query scratch and BF16 gated
output. These staged checks do not establish full-model quality.

The 17-row sparse fixtures measured 5842.1 microseconds for NVFP4 and
3106.8 microseconds for FP8 at 250 W in the direct run, with eight calls,
input resets outside timing and unlocked clocks. As with the GDN timings,
these short synthetic runs are not an engine comparison. The changed layer
loop compiles for both targets, and the attention chain links against the
Blackwell implementations; Blackwell execution remains unverified.

The complete isolated CMake build and all 17 registered GPU tests pass on
Linux with warnings treated as errors. The alias-strengthened attention
test also passes its targeted CTest rerun. See the [engine build audit](turing-engine.md)
for the remaining integration gates.
Next: load a native model. Full generation, greedy identity,
quality evaluation and matched Qwen measurements remain pending.

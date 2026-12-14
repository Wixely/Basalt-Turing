# Finishing SwiGLU rows in parallel on Turing

Measured 2026-12-13. Review 2026-12-20. Owner agent.

On a Linux Quadro RTX 8000 48 GB at 250 W, the four-row gate and up
projection took **6.93% less time**. Structured decode improved 1.88%.
The gain across the six short requests was 0.65%. Prose barely changed.

The [Turing kernel](../../src/kernels/cuda/turing/nvfp4_blocks.cu)
previously used one thread to finish every row after the four warps
wrote their partial sums. Each row now has its own thread for the final
addition, scaling, activation and store. The four-row kernel also
unrolls the weight loop by three. The 5,120-input projection has 80
blocks of 64 weights, visited in strides of 32 blocks. The last stride
uses only half the threads. The loop retains its bounds check for other
shapes. Each output sums the same partial products in the same order.

## Kernel measurements

We timed 512 calls per width after at least 45 ms of warm-up per width,
using CUDA events. Each process ran widths two, three and four in order.
The benchmark used two synthetic 17,408 × 5,120 NVFP4 matrices, Q8
activations, device scales and FP32 output. Times include the Q8 layout
split where used. Bandwidth counts both weight matrices once per call,
100,270,080 bytes in total, regardless of row count.

| Rows | Before A1 µs | After B1 µs | After B2 µs | Before A2 µs | After GB/s | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 202.96 | 202.68 | 202.70 | 203.06 | 494.70 | 0.16% |
| 3 | 208.04 | 207.44 | 207.54 | 208.08 | 483.00 | 0.27% |
| 4 | 235.79 | 219.06 | 219.78 | 235.71 | 456.98 | 6.93% |

Unrolling the three-row kernel too cost time in the initial screen.
The four-row kernel used 72 registers per thread, up from 64, with
zero spills. All active output hashes matched at each width.

## Engine measurements

Both Release builds ran Qwen3.8-27B QUASAR NVFP4 with dense matrices on
the GPU, host embeddings and no expert tiers. We used the native client
with `--spec 4 --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0`,
greedy sampling and seed 42. Each fresh process ran a structured warm-up
then the [six short requests](turing-paired-projections.md#engine-comparison).
All generated 64 tokens and reused zero prompt tokens. Rates divide
tokens after the first by pooled native decode seconds.

| Tokens/s | Before A1 | After B1 | After B2 | Before A2 | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured | 76.35 | 77.74 | 77.61 | 76.14 | +1.88% |
| Conversation | 54.17 | 54.41 | 54.33 | 54.06 | +0.47% |
| Prose | 46.20 | 46.25 | 46.21 | 46.19 | +0.07% |
| Combined | 56.39 | 56.75 | 56.68 | 56.30 | +0.65% |

Each process needed 153 verification passes. Across 756 timed tokens
per build, mean time per pass fell from 43.85 to 43.56 ms and throughput
rose from 22.81 to 22.96 passes/s. The first process took 24 seconds to
become ready, versus 5–6 seconds later. Loading weights accounted for
22 seconds of the first startup, consistent with a cold file cache.
Startup and prefill are outside the decode measurements. Peak sampled
temperature was 46.41 °C with no software thermal slowdown.

All 24 timed answers matched the archived token IDs. These results cover
the three-draft configuration. The live two-draft service cannot use the
four-row optimization. The [two-draft follow-up](turing-projection-stores.md)
measured the other projections at three rows.

## Parity and evidence

The [GPU test](../../tests/kernels/turing/nvfp4_blocks.cpp) now moves
the same input through every lane that finishes a row at widths two,
three and four. Both builds passed. The frozen SwiGLU hashes matched
on all five geometries. Maximum absolute and relative differences from
the separate GPU products and activation were zero. For 17,408 outputs
and 5,120 inputs, the sampled CPU double comparison on quantized inputs
gave maximum absolute error 7.08e−6 and maximum relative error 8.00e−6
with a denominator floor of 1e−6. The reduction order stayed the same.
We did not rerun the BF16 quality suite.

The baseline was `9cb044e05`. The candidate changed only the Turing
NVFP4 kernel in the engine build. The private archive includes both
kernel sources, GPU tests, drivers, logs, token IDs and GPU samples.

- Baseline executable SHA-256 `064d782bac745ae44f649107fe509f1226cd2a014520ac1396eb1178a9e58980`
- Candidate executable SHA-256 `7ecdaa9d5d4ad21be38155bdec1781e8b655b2988e9e6ea5f2547ff4510d79de`
- Archive SHA-256 `ec0bdccf92140b198663f161480faa2578d750b30e1ae164bae010b0abf21168`

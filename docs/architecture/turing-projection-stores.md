# Finishing paired projections in parallel

Measured 2026-12-13. Review 2026-12-20. Owner agent.

On the Linux Quadro RTX 8000 48 GB at 250 W, two-draft decode improved
**1.01%** across six short requests. Both builds needed 164 passes per
run. Mean time per pass fell from 42.33 to 41.91 ms, raising the rate
from 23.62 to 23.86 passes/s.

The [paired NVFP4 kernel](../../src/kernels/cuda/turing/nvfp4_blocks.cu)
previously used one thread to finish every output after the four warps
wrote their partial sums. At three rows and two output channels that
thread handled six sums and stores. Now six threads each handle one.
The order of the four partial sums and the BF16 residual rounding stay
the same. The change needs no extra buffer or model conversion.

We also tested rearranging Q8 activations before the fused gate and up
projection. It saved less than 1% at three rows in a preliminary run.
Streaming weight loads slowed that path. Neither change is included.

## Decode on the two-draft configuration

| Tokens/s | Before A1 | After B1 | After B2 | Before A2 | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured | 66.12 | 66.81 | 66.73 | 66.11 | +0.99% |
| Conversation | 54.11 | 54.69 | 54.60 | 54.10 | +0.99% |
| Prose | 46.53 | 47.05 | 46.98 | 46.53 | +1.04% |
| Combined | 54.45 | 55.04 | 54.96 | 54.45 | +1.01% |

Both Release builds ran Qwen3.8-27B QUASAR NVFP4 with dense matrices
on the GPU, host embeddings and no expert tiers. The native client used
`--spec 3 --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0`,
temperature zero and seed 42. Each fresh process ran one structured
warm-up and two requests per group in table order. Each generated 64
tokens with zero prompt reuse. Rates pool 63 tokens per request over
native decode seconds, excluding load, prefill and the first token.

Decode took 6,942.4, 6,868.2, 6,878.0 and 6,942.4 ms in run order.
The two baseline totals happened to match to 0.1 ms. The individual
request times differed. Peak sampled temperature was 47.47 °C with
no software thermal slowdown. These measurements cover the native
engine. We left the running API unchanged.

## Three-row projection times

CUDA event means in microseconds per call include the Q8 layout split.
Each process ran 512 timed calls per shape and width after at least
45 ms of warm-up. Effective bandwidth counts each NVFP4 weight block
once per call. The 10,240-output shape wrote scaled FP32. The others
added a BF16 residual.

| Output × input | A1 µs | B1 µs | B2 µs | A2 µs | After GB/s | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,120 × 17,408 | 110.76 | 107.53 | 107.66 | 110.73 | 465.96 | 2.85% |
| 5,120 × 5,120 | 39.64 | 36.03 | 36.09 | 39.45 | 408.92 | 8.81% |
| 10,240 × 5,120 | 66.43 | 65.87 | 65.89 | 66.32 | 447.65 | 0.75% |
| 5,120 × 10,240 | 68.49 | 65.04 | 65.12 | 68.36 | 453.14 | 4.88% |

## Verification

All 24 timed answers matched the archived reference token IDs. All 12
active output hashes across widths two, three and four matched between
builds. Both passed the [GPU parity test](../../tests/kernels/turing/nvfp4_blocks.cpp).
It moves an input through each position, checks scaled FP32 and BF16
outputs and verifies that the surrounding residual rows stay untouched.
The frozen products and SwiGLU results matched across five geometries.

Maximum absolute and relative differences from the unchanged full-window
reference were zero. Across both FFN shapes, sampled products differed
from CPU double on quantized inputs by at most 2.96e−6 absolute and
7.85e−6 relative, with a denominator floor of 1e−6. The exhaustive
scale-pattern case reached 0.0078125 absolute and 2.46e−6 relative,
unchanged from baseline. We did not rerun the BF16 quality suite.

## Evidence and follow-up

The baseline was `556156b27`. The candidate changed only the product
kernel in the engine build. The private archive includes both sources,
drivers, build logs, test results, token IDs, timings and GPU samples.
The [two-draft profile](turing-two-draft-profile.md) breaks down verification,
drafting and recurrent state commits after this change.

- Baseline executable SHA-256 `ed21522c7742de7fd87c853f5b7d35315541a5f17e388a37d2838f61b2c25cca`
- Candidate executable SHA-256 `66d6dacbe229379a1332873c84e62aa1f9429cd7beae9d9208aac4c0bf180448`
- Archive SHA-256 `2babe16a2a53d0e9c8cd0327f7703c64e53d910b961387b244555bdeac47e783`

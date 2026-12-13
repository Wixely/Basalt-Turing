# Sharing Q8 activations across NVFP4 outputs

Measured 2026-12-12. Review 2026-12-19. Owner agent.

The four-row FFN down projection took **16.7% less time** on the
Quadro RTX 8000 48 GB when a CUDA block computed two adjacent output
channels. Both channels read the same Q8 activations. Each has its own
FP32 accumulation and retains the original warp reduction order,
scaling and BF16 residual rounding.

The [Turing product kernel](../../src/kernels/cuda/turing/nvfp4_blocks.cu)
pairs outputs only at verification widths three and four with an even
number of output channels. Odd output counts, other widths and fused
SwiGLU keep their previous work per block. The change needs no new
model pack or global workspace.

## Projection times

CUDA event means in microseconds per call include the Q8 layout split.
The driver used synthetic NVFP4 blocks, Q8 activations, tensor scales
and a BF16 residual except for the 10240-output product, which wrote
scaled FP32. We warmed the GPU before the baseline, ran A, B, B, A and
timed 512 calls per shape and width in each process after warm-up.

| Output × input | Width | Before | Paired | Time saved |
| --- | ---: | ---: | ---: | ---: |
| 5120 × 17408 | 3 | 116.62 | 110.75 | 5.0% |
| 5120 × 17408 | 4 | 145.79 | 121.47 | 16.7% |
| 5120 × 5120 | 3 | 40.74 | 39.53 | 3.0% |
| 5120 × 5120 | 4 | 46.03 | 44.75 | 2.8% |
| 10240 × 5120 | 3 | 68.17 | 66.07 | 3.1% |
| 10240 × 5120 | 4 | 81.94 | 75.97 | 7.3% |
| 5120 × 10240 | 3 | 68.82 | 68.25 | 0.8% |
| 5120 × 10240 | 4 | 76.03 | 73.37 | 3.5% |

All eight active-output hashes matched in all four processes. The
`turing_nvfp4_blocks` GPU test passed, including odd output counts,
frozen products, multiple widths and exact cancellation. An earlier
two-iteration unroll reached about 138 microseconds on the four-row
down projection but barely changed combined decode throughput.

## Engine comparison

We compared `485279f0d` with `f9b07fc36` on the same 250 W card using
the [six short requests and QUASAR NVFP4 pack](turing-decode-stages.md#second-experiment-results).
Both Linux Release builds used adaptive drafting, `--spec 4`, FP16 KV,
context 4096, one running request, prompt cache off, temperature zero
and seed 42. Each fresh process ran one structured warm-up first.
All requests generated 64 tokens and reused zero prompt tokens.

| Tokens/s | Baseline A1 | Paired B1 | Paired B2 | Baseline A2 | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured | 73.40 | 76.20 | 75.98 | 72.91 | +4.02% |
| Conversation | 53.72 | 54.41 | 54.39 | 53.54 | +1.43% |
| Prose | 45.66 | 46.12 | 46.13 | 45.53 | +1.17% |
| Combined | 55.41 | 56.40 | 56.36 | 55.19 | +1.96% |

Workload rows average the two request rates per process. Combined
throughput rose from 55.30 to 56.38 tokens/s over 756 timed tokens per
build, excluding the first token. All 24 timed outputs matched the
archived references. Each process took 35 structured, 54 conversation
and 64 prose windows. These comparisons isolate the Sandstone change.
They do not update the earlier llama.cpp measurements.

## Draft depth after the FP8 and NVFP4 changes

We kept the existing acceptance rule. The latest-window rule helped
when prose turned into a list, but cost 3.5% on conversation. Removing
the early cap helped the reverse transition and cost 3.9% on conversation.
One process per setting is too little evidence to change the default.

| Tokens/s with paired projections | Structured | Conversation | Prose to list | List to prose | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current request history, up to three drafts | 74.71 | 54.25 | 57.75 | 63.29 | 61.07 |
| Latest window, up to three drafts | 74.09 | 52.38 | 60.69 | 63.22 | 61.77 |
| No early cap, up to three drafts | 73.09 | 52.15 | 59.60 | 65.48 | 61.96 |
| Up to two drafts | 64.48 | 54.95 | 58.24 | 59.09 | 58.85 |

Each process ran a warm-up and four timed requests in table order.
The first two generated 64 tokens each. The two new requests generated
160 tokens each. One asked for an explanation of square numbers followed
by a JSON array, the other for integers 1 through 24 followed by a lesson
on primes. We decoded the IDs to confirm both format changes. All four
settings returned identical IDs on each prompt. The combined column
covers 444 timed tokens per process, so the longer requests carry more
weight than the first two.

The current rule backs off below 80% cumulative acceptance after four
offers and allows a retry every 16 windows. The latest-window variant
backed off after any rejection in the last window. All settings retained
confidence-based verification. The latest-window variant needed 57
windows where the current rule needed 64 on prose to list. We excluded
an earlier screening run that overlapped a GPU microbenchmark.

The [draft recovery experiments](turing-draft-recovery.md) compare
earlier retries after two and four fully accepted windows. They cover
both transition directions and conversation on fresh prompts.

## Evidence

The private archive contains source variants, drivers, build logs,
timings, GPU test output and generated IDs.

- Baseline executable SHA-256 `c56e55c2f0271418dbe22fb5c6af7e0497dc6a9c0e575b4f5a22caaa47e5a07b`
- Paired executable SHA-256 `9d2be73f37145a517a8ed54415a250a91682d4e2095b9aa4a985b52a6050b9f3`
- Archive SHA-256 `54a1fd81a796bf9d382b4086f65dbfd6d4de905b05d3e289015e93afcaa835a6`

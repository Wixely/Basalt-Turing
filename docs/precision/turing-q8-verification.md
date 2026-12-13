# Aligned Q8 reads during Turing verification

Measured 2026-12-12 on a Quadro RTX 8000 at 250 W. Review 2026-12-19.
Owner: agent.

The [layout experiment](../architecture/turing-mtp-activation-layout.md)
led to a change in the Turing NVFP4 window products. A GPU pass copies
the Q8_1 codes into aligned 16-byte groups and places all scale and
sum pairs after the window. The BF16 window scratch has room for this
copy and is idle during these products. The original Q8_1 rows stay
available to other consumers. No model conversion or extra allocation
is needed.

The down, attention and GDN projections use this layout for two to four
rows. Gate/up uses it at three and four. Single-token decode, larger
batches, prompt chunks and Blackwell keep their earlier paths. The
integer dots, accumulation order, scaling and residual rounding stay
the same. The standalone CUDA compile phases totalled 1.64 s.

## Short engine comparison

The baseline was `19eb735ea`. Both Linux Release builds used CUDA 13.0.88,
GCC 13.3, `sm_75`, the [NVFP4 pack](../architecture/turing-model.md),
GPU dense matrices, host embeddings, no experts or vision, and an idle
text service on the card. The 475-row path and FFN weight cache were off.
The native client used `--max-context 4096 --kv fp16 --max-running 1
--prompt-cache 0 --spec 4`, temperature zero and seed 42. Clocks were
unlocked. Peak sampled temperature was 45.22 C with no sampled software
thermal slowdown.

Each process ran five requests. One structured warm-up preceded two
structured requests bracketing two conversations. Leading token IDs
ran from 42 through 46. All requests generated 96 tokens with zero
prompt reuse. Rates cover the last 95 tokens and exclude prefill.
The table shows process means in run order.

| Tokens/s | Baseline A1 | Aligned B1 | Aligned B2 | Baseline A2 | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured, 99 input tokens | 53.47 | 69.75 | 69.66 | 53.19 | +30.7% |
| Conversation, 39 input tokens | 42.00 | 50.73 | 50.71 | 42.34 | +20.3% |

Structured output used 26 windows throughout. Mean time per window
fell from 68.51 to 52.42 ms. Conversation averaged 41.25 versus 38.5
windows, so adaptive choices contributed to that gain. These shorter
requests cannot be ranked against the earlier 256-token llama.cpp runs.

A separate `basalt-bench --spec 4 --seed 42 -t conv -p 2048 -r 1`
run produced 1,072 tokens in 422 windows at 51.98 tokens/s, 48.87 ms
per window and 20.46 passes/s. Reading 2,110 tokens took 2,383 ms.
This is one integration check.

## Draft depth

A second comparison used the same aligned binary with experimental
buffered weight reads in all four processes. Only the maximum width
changed. The fixture sequence and scoring stayed the same.

| Tokens/s | Width 3 | Width 4 | Width 4 | Width 3 |
| --- | ---: | ---: | ---: | ---: |
| Structured | 65.86 | 69.47 | 69.28 | 65.60 |
| Conversation | 52.43 | 50.60 | 50.49 | 52.26 |

Width four saved seven windows on structured output and gained 5.5%.
It lost 3.4% on conversation despite saving three windows. Retain the
existing adaptive policy and the installed width-three ceiling for mixed
traffic. All 3,840 output IDs across both comparisons matched the
corresponding baseline request, including the first token of each.

## Kernel and quality checks

CUDA events in microseconds per call, 512 repetitions after 150 ms
warm-up, including the candidate's conversion. Synthetic inputs used
the actual FFN shapes, device scales, SwiGLU and BF16 residual addition.

| Operation | Rows | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate/up | 1 | 200.830 | 199.551 | 199.697 | 199.556 |
| Gate/up | 2 | 203.105 | 203.160 | 203.145 | 203.362 |
| Gate/up | 3 | 244.804 | 208.484 | 208.612 | 245.968 |
| Gate/up | 4 | 302.090 | 238.412 | 238.527 | 304.093 |
| Down | 1 | 103.488 | 103.458 | 103.560 | 103.514 |
| Down | 2 | 129.988 | 108.205 | 108.150 | 130.861 |
| Down | 3 | 186.624 | 119.880 | 120.092 | 187.792 |
| Down | 4 | 246.359 | 159.628 | 160.598 | 248.648 |

All eight output hashes matched. The GPU suite checked exact packed
bytes, unchanged input, prefixes, relocation, graph replay, zero rows,
scales, activation and cancellation. Absolute and relative differences
from the frozen results were zero. Across the two FFN geometries,
maximum errors against CPU double on quantized inputs were 2.96e-6
absolute and 7.85e-6 relative for products, 2.57e-5 and 8.09e-6 for
SwiGLU. The exhaustive scale-pattern case had a larger product error
of 0.0078125 absolute and 2.45e-6 relative, unchanged from baseline.

The width-four BF16 reference check (`--kld 2 --kld-t 4`) reproduced all
510 earlier scored rows byte for byte. Mean KL was 0.0178815 nats and
top-1 agreement 93.14%. Wider quality coverage, Windows execution and
concurrent requests remain open.

The [parallel SwiGLU row test](../architecture/turing-swiglu-rows.md)
later reduced four-row gate/up time to 219.42 µs on the 250 W RTX 8000.
It reproduced the frozen GPU results and all 24 greedy responses.
The [projection store change](../architecture/turing-projection-stores.md)
also reproduced the frozen outputs and checked that a residual update
leaves the rows outside its window untouched.

## Evidence

SHA-256 values in baseline, candidate and buffered candidate order

- `166146f617341140cab34449539c651c70fab1eca04eccab7393b6ab4c03b80c`
- `ccde930a027a332089281d1db8efb6b08ed21f673094276228b9cc46f47f2707`
- `c3199facfaa6700f8b39d35aec7a572fefd2d24036274c39113342f5d2c41a9d`

The private archive contains the source changes, drivers, prompt IDs,
response records, GPU samples, kernel results and quality rows. SHA-256
`114cd52b063bfa15120d3250635cafc21bcd6178f8efe906a5329e33351733d7`.

# RTX 8000 structured decode investigation

Measured 2026-12-12. Review 2026-12-19. Owner: agent.

The [engine follow-up](../precision/turing-q8-verification.md) tested
aligned Q8 reads in the Turing verification kernels. In the initial
probe, the down projection accounted for 94 of the 160 microseconds saved
per four-row gate/up and down pair in a synthetic GPU check. The serving
engine was unchanged during this probe.

## Why verification time matters

The [wide MTP comparison](turing-wide-mtp.md#configured-engine-comparison)
used Qwen3.8-27B on one Quadro RTX 8000 at 250 W. The largest measured
deficit came from a 99-token prompt requesting repetitive JSON. With
up to three drafts in both engines, Sandstone generated 54.23 tokens/s
and llama.cpp 64.83. Their weights and continuations differ.

In the archived warm requests, Sandstone took 4705.5, 4711.8, 4687.3
and 4705.7 ms for 255 tokens after the first token. Each took 66
verification windows and reported 192 accepted drafts out of 194.
llama.cpp reported 191 of 191 each time. The engines count drafts
differently. The window count alone bounds the gain from acceptance.

At four tokens per window, 255 tokens need at least 64 windows. Even
at that minimum, holding the measured 71.25 ms/window fixed gives
about 55.9 tokens/s. At 66 windows, matching the measured llama.cpp
rate would require about 59.6 ms/window, a reduction of 11.7 ms.
This calculation concerns one highly predictable fixture. It does
not describe acceptance on ordinary prose.

## Activation layout experiment

The current Q8_1 block interleaves four bytes of scale metadata with
32 quantized bytes. The probe placed each row's codes first, then its
metadata, preserving both and the row size. Each lane read 16 aligned
bytes in one `int4` and used the same integer dot products, reduction
order and scales. The weight format stayed unchanged.

The first probe prepared the layout on the host. A second probe timed
a separate GPU conversion before **each** candidate product, including
the extra launch. It used device tensor scales, SwiGLU on the paired
17,408 × 5,120 gate/up matrices and a BF16 residual add on the
5,120 × 17,408 down matrix. Both started from synthetic packed Q8_1
activations and NVFP4 weights with varied scales, seed 173.
The measurements exclude the common initial quantization.

One RTX 8000 at 250 W, idle text API resident, no model load or expert
tiers. CUDA events timed 512 repetitions after at least 150 ms warm-up
per case. Each column is a separate process, in run order. Times in
microseconds per call include conversion for B. Negative changes are
faster. T counts rows including the anchor.

| Operation | T | Current A1 | Split B1 | Split B2 | Current A2 | Time change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate/up | 1 | 199.696 | 201.920 | 201.932 | 199.599 | 1.1% |
| Gate/up | 2 | 203.092 | 204.967 | 205.154 | 203.219 | 0.9% |
| Gate/up | 3 | 239.473 | 208.444 | 208.484 | 243.771 | -13.7% |
| Gate/up | 4 | 300.761 | 237.305 | 236.816 | 304.088 | -21.6% |
| Down | 1 | 103.469 | 105.234 | 105.275 | 103.468 | 1.7% |
| Down | 2 | 128.716 | 108.439 | 108.464 | 129.868 | -16.1% |
| Down | 3 | 185.366 | 118.928 | 119.089 | 186.256 | -36.0% |
| Down | 4 | 244.960 | 150.741 | 149.829 | 244.231 | -38.6% |

The combined mean fell from 427.4 to 327.5 microseconds at T=3 and
547.0 to 387.3 at T=4. These are sums of isolated operations. Across
64 layers, the four-row difference would account for about 10.2 ms
if every layer saved the same amount. CUDA graph replay, other kernels,
mixed window sizes and the adaptive policy can change that result.
The one-row pair took 1.3% longer.

For each case we reset the residual and hashed the full active output
after one call. All eight hashes agreed across the four processes.
These checks cover the sampled inputs only. CPU-reference parity,
graph replay, greedy identity and engine timings remain open.

## Follow-up

The [verification results](../precision/turing-q8-verification.md)
cover the integrated products, GPU parity tests and short requests.
The [window FFN](../../src/dense/forward.cpp) shares the aligned
layout with other NVFP4 window projections.

The baseline [NVFP4 kernel](../../src/kernels/cuda/turing/nvfp4_blocks.cu)
is from `1c6491374`. Its LF-normalized source SHA-256 is
`ce20b25db860930da024c3d26547698b70de64a2b564938678c7a61cd3ba4eac`.
Candidate SHA-256
`71f9c96e098deaaa223166200ccf0790dd14447c020193d4cafc6caa6261ceea`.
The private archive contains both sources, both probe drivers, build
commands and raw outputs. SHA-256
`ea99626fcc074200a3f6fad448a7064740edd03de11304917fc135d45ad93eda`.

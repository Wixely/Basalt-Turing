# 475-row document comparison

Measured 2026-12-12. Review 2026-12-19. Owner: agent.

The [cutoff test](turing-vision-image-stage-detail.md#475-row-prompt-cutoff)
selected all eight of the 30 frozen DocVQA pages with 475 visual rows.
One subsequent llama.cpp run used the same images, questions, order and
generation limits. Both engines ran on the RTX 8000 at 250 W with a
4096-token context, FP16 K/V, one slot, a 512-token image cap and no
drafting. Page 00 warmed each process. Its 44.06 s llama.cpp response
is excluded. Every timed request reported zero cached tokens.

| Warm mean | Sandstone 480 | Sandstone 475 | llama.cpp |
| --- | ---: | ---: | ---: |
| HTTP wall | 1285.7 ms | 1114.3 ms | 1382.1 ms |
| Reported prompt | 923.2 ms | 729.3 ms | 1002.4 ms |
| Reported generation | 211.1 ms | 237.0 ms | 249.6 ms |
| Output tokens | 7.13 | 7.88 | 7.25 |
| Normalized exact matches | 7/8 | 7/8 | 7/8 |

The 475-row build took 19.4% less wall time than llama.cpp. All three
missed page 10. Sandstone used NVFP4, llama.cpp build b12977-1579b0254
used Q4_K_M. The engines may time different parts of image processing
inside their prompt counters. Compare HTTP wall for the full request.
The two Sandstone means come from the earlier ABBA run. The separate
llama.cpp run gives a directional comparison on these pages only.

## Fixed answers

The native scorer used the same FP16 embeddings in both processes,
with prompt caching off. Each image hash matched the manifest and
each prompt length matched the API. Targets were the seven correct
control answers and the first published answer for page 10. Across
48 forced positions, 47 top choices matched. The one change was on
page 10. Mean control-to-candidate KL was 0.001462 nats using the
shared top 256 entries and one residual bucket. Minimum shared mass
was 82.2%, so this estimate can miss differences in the tail.
Candidate/control perplexity was 1.0040 with a 95% case bootstrap
interval of 0.9956 to 1.0152.

Text prompts also use this path. Seven slices of technical prose at
474 through 480 prefill rows each supplied 32 fixed continuation
tokens. The two unchanged widths matched every top choice. Inside the
changed range, 156/160 matched. Across all seven slices, mean coarse
KL was 0.000375 nats and the perplexity ratio was 0.9971 (95% case
interval 0.9936 to 1.0007). Some slices overlap. An earlier stress
test forced eight more tokens from a repeating letter pattern at each
width. All 56 top choices matched, but the ratio was 0.2494 with a
wide interval of 0.0509 to 1.7129. Both engines frequently preferred
the end token while assigning very small probabilities to the forced
letters. Neither test establishes general text quality.

## Installed build

The cutoff is from `96e582365`. The two scoring binaries used the
same image scoring source and differed in the cutoff. Their SHA-256
values were
`3095d3a08f466eae8155eb9beafbddefd7971ba8c09ccda875956cf6e22d35a7`
and `359b120ae648a12ef3841a0d4a2d6f403da55f203d33459435f56c5cd96e5553`.
The second binary now serves the opt-in endpoint. Its hash differs
from the timed candidate. The HTTP comparison above applies to the
timed builds. The [deployment record](../architecture/turing-vision-opt-in.md)
identifies the rollback binary.

Two inline JPEG requests returned HTTP 200 with zero reuse. Page 03
gave the design of volumetric apparatus after 23.31 s including load.
Page 07 gave December 7, 1999 in 1.223 s, with 756 ms prompt work,
310 ms generation and 0.8 s to first token in the server log. The
GPU had 5,130 MiB free after the second request.

The private qualification archive includes the raw score rows,
token streams, embedding hashes, analysis, llama.cpp responses and
deployment checks. SHA-256
`a402aa3fce5671d756eeafb8c6ef94c231aeed21d5f26dd3a56aaf5986d161fd`.

## Installed build on all 30 pages

The deployed binary served the full frozen DocVQA sample, followed
by llama.cpp b12977-1579b0254 on the same card. Each process warmed
up on a separate photograph. The clients sent identical inline JPEGs
in the same order with greedy decoding and a 64-token output limit.
Image hashes and prompt counts matched. No timed request reused tokens.

| Warm requests | Sandstone NVFP4 | llama.cpp Q4_K_M |
| --- | ---: | ---: |
| Mean HTTP wall | 1060.8 ms | 1427.9 ms |
| Median HTTP wall | 1026.6 ms | 1399.3 ms |
| Mean reported prompt | 736.3 ms | 1089.3 ms |
| Mean reported generation | 179.2 ms | 203.2 ms |
| Total output tokens | 186 | 183 |
| Normalized exact matches | 25/30 | 24/30 |

Sandstone finished first on all 30 pages, saving 367 ms per answer
on average (25.7% less wall time). The engines agreed on which pages
they missed except for page 13. Both read the same four items.
Sandstone separated them with hyphens as in the reference, llama.cpp
with commas. The scorer folds case and whitespace but keeps punctuation.
This sample gives no clear evidence of an accuracy advantage.

The previous Sandstone build missed the same five pages. Only its
answer on page 10 changed. These separate runs compare the installed
configurations, including their different quantizations. The sample
includes the eight pages used to tune the cutoff.

Private request and response archive SHA-256
`07091be0f1e5cc3fef573e43b380a1a5183e78ae5770d1eca825a3329142ee4b`.

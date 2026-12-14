# Qwen3.8-27B on the Quadro RTX 8000

Measured 2026-12-13 on one 48 GB Turing GPU under Linux x86-64, ECC enabled,
250 W. Sandstone used revision `b4d9cd3c3`. llama.cpp used build 12977
(`1579b0254`). Each process ran alone on the GPU apart from an idle resident
text service. Each run started a fresh engine and excluded loading and one
warm-up request. Startup varied by tens of seconds, so these results apply
to warm inference.

## What the text comparison controls

Both engines read the same token IDs. Sandstone used the native QUASAR
NVFP4 pack with host embeddings. The NVFP4 llama.cpp run used the
[same weights in GGUF](turing-nvfp4-comparison.md). We checked all 400
NVFP4 tensors and 867 other tensors and verified the resulting file hash.
The GGUF inherited its name from the installed Q4_K_M metadata template.
We also ran that installed Q4_K_M model separately as a practical baseline.
Changing the engine can change arithmetic, cache layout, draft acceptance
and output even when the weights match.

Both used one slot, 4,096 context tokens, FP16 K/V, GPU dense layers,
temperature 0, seed 42, normal EOS and no prompt reuse. Each generated
32 tokens. We checked the prompt lengths, reuse counters and output counts.
Sandstone took native `BGEN` requests with `--max-context 4096 --max-running 1
--kv fp16 --prompt-cache 0`. llama.cpp took non-streaming `/completion`
requests with `cache_prompt=false`, `return_tokens=true` and
`--ctx-size 4096 --parallel 1 --gpu-layers 99 --flash-attn on --cache-type-k f16
--cache-type-v f16 --threads 8 --no-webui --metrics`.

| Draft limit | Sandstone | llama.cpp |
| --- | --- | --- |
| Three | `--spec 4` | `--spec-type draft-mtp --spec-draft-n-max 3` |
| Zero | `--spec 1` | `--spec-type none` |

For each limit, the order was llama.cpp NVFP4, llama.cpp Q4_K_M,
Sandstone, Sandstone, llama.cpp Q4_K_M, llama.cpp NVFP4. We ran three
drafts first. Each pair follows ABBA order. Within each run we warmed
up on a 99-token list, then measured a structured list (99), conversation
(39), dispatcher briefing (788) and TypeScript task (792). The list warm-up
starts with ID 42. The measured list and conversation start with ID 43.
The two longer prompts use the chat template directly.

## Text results

The [48 timing rows](turing-current-text.csv) use the order above. Each
output fingerprint is the first ten hex digits of SHA-256 over decimal IDs,
one per line with LF endings. Decode rate divides the total number of
intervals after the first token (31 per request) by total decode seconds.
Sandstone reports this time in `BDONE` and llama.cpp in `predicted_ms`.

| MTP | Engine | Pass 1 tok/s | Pass 2 tok/s | Pooled tok/s | Short prompt tok/s | Medium prompt tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| On | Sandstone | 64.10 | 64.14 | **64.12** | 62.77 | 65.52 |
| On | llama.cpp NVFP4 | 39.31 | 39.14 | 39.23 | 36.54 | 42.34 |
| On | llama.cpp Q4_K_M | 50.74 | 52.75 | 51.73 | 44.81 | 61.17 |
| Off | Sandstone | 28.92 | 28.93 | **28.92** | 29.03 | 28.81 |
| Off | llama.cpp NVFP4 | 25.43 | 25.47 | 25.45 | 25.47 | 25.44 |
| Off | llama.cpp Q4_K_M | 25.22 | 25.10 | 25.16 | 25.17 | 25.15 |

Short prompts have 39–99 input tokens and medium prompts have 788–792.

Sandstone led llama.cpp NVFP4 by 63.5% with MTP and 13.6% without it.
The corresponding leads over Q4_K_M were 24.0% and 14.9%. The Q4_K_M
MTP rate rose 4.0% between passes with the same output IDs. On the two
medium prompts Sandstone led that configuration by only 7.1%. The
conversation alone accounts for much of the larger overall gap.

All configurations repeated their own outputs. With matching weights the
engines agreed on three of four prompts in each mode. They first differed
at conversation token 22 with MTP and 27 without it. On the three matching
prompts, MTP decode was 67.18 versus 43.93 tokens/s (+52.9%). Without MTP
it was 28.89 versus 25.44 (+13.5%). Only the TypeScript output matched
Q4_K_M in both modes. These short continuations establish timing and token
agreement. They give little evidence about answer quality.

Weight format alone cannot explain the lead. With MTP, Sandstone reported
82 accepted drafts out of 98 per pass and llama.cpp NVFP4 reported 85
out of 114. Different draft schedules and verification costs remain part
of the comparison. The 512-row option affects prompt processing only.

### Prompt processing

| MTP | Mean time for 788 and 792 input tokens | Sandstone | llama.cpp NVFP4 | llama.cpp Q4_K_M |
| --- | --- | ---: | ---: | ---: |
| On | ms per prompt | 1,094 | 1,624 | 1,374 |
| Off | ms per prompt | 1,077 | 1,571 | 1,287 |

These are engine counters. Sandstone's `DONE` prefix time omits the final
prompt token, which takes another 34–35 ms through first-token generation.
llama.cpp reports `prompt_ms`. The two interfaces have different timing
boundaries, so use these numbers as diagnostics. We did not measure text
HTTP latency or repeat the near-256K test.

## Vision

Both servers received the same inline JPEG and question followed by
`Answer with a short phrase only.` through non-streaming
`/v1/chat/completions`. We measured complete loopback HTTP time with curl.
We used temperature 0, seed 42, `reasoning_effort=none`, 64 output tokens
maximum, one slot, FP16 K/V, 4,096 context and no drafting. Sandstone
used the existing API with the rebuilt engine and encoder, lazy loading,
a media-only checkpoint, a 512-token default image budget and a 1,024
ceiling. llama.cpp used the installed Q4_K_M model and projector, the
text flags above with speculation off, `--no-context-shift --image-min-tokens 64
--image-max-tokens 512 --no-cache-prompt`. This compares two complete
serving configurations with different weights.

Order was llama.cpp, Sandstone, Sandstone, llama.cpp. Each warmed up
on validation row 89. The eight measured pages came from the previously
frozen DocVQA sample, validation rows `44 + 669*i` for `i = 0..7` of
`mm-eval/DocVQA` revision `1793c0ae6e2858b2d41834558dac59b35d507d17`.
We verified the JPEG hashes. Exact match accepts any reference after
lowercasing, trimming and collapsing whitespace. This is a small regression
check with a stricter metric than official DocVQA scoring.

Times are milliseconds. Input and output token counts matched across
all four passes and every measured request reported zero cached tokens.

| Validation row | Input | Output | Sandstone 1 | Sandstone 2 | llama.cpp 1 | llama.cpp 2 | Exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 44 | 510 | 6 | 1042.1 | 1054.0 | 1279.4 | 1332.8 | Yes |
| 713 | 514 | 5 | 996.2 | 1003.0 | 1226.3 | 1293.6 | Yes |
| 1382 | 513 | 5 | 999.6 | 1005.3 | 1246.2 | 1337.1 | No |
| 2051 | 514 | 4 | 2013.9 | 2009.8 | 1268.8 | 1355.2 | Yes |
| 2720 | 506 | 7 | 1066.1 | 1064.7 | 1320.1 | 1381.5 | No |
| 3389 | 510 | 3 | 927.1 | 924.5 | 1149.9 | 1214.9 | Yes |
| 4058 | 530 | 2 | 901.1 | 900.5 | 1225.4 | 1339.4 | Yes |
| 4727 | 509 | 3 | 918.1 | 921.3 | 1146.3 | 1218.1 | Yes |

Sandstone averaged **1,109.2 ms** versus **1,270.9 ms** for llama.cpp
(12.7% less time). Medians were 1,001.3 and 1,274.1 ms. The two
Sandstone passes averaged 1,108 and 1,110 ms. llama.cpp varied more,
from 1,233 to 1,309 ms. One-second GPU samples peaked at 43.69 °C
across the experiment and showed no software thermal slowdown.

Both engines scored 6/8 on each pass and agreed after trimming. Both
returned a number in place of an author and year on row 1382. On row
2720 both omitted a space between initials, which exact match penalizes.

### One second waiting for the upload

Row 2051 was the only measured JSON body over 1 MiB (1,888,266 bytes).
Both Sandstone passes took about two seconds despite only 720–721 ms
of reported prompt time and 104 ms of decode. We kept both observations.

In a separate replay, curl 8.14.1 sent `Expect: 100-continue` and logged
that it stopped waiting for the interim reply. Sandstone's
[HTTP handler](../../serve/handler.py) uses HTTP/1.0. With curl defaults
the upload finished after 1,001.7 and 1,002.1 ms. With `-H 'Expect:'`
it finished after 0.625 and 0.672 ms. This isolates a client/server delay
before inference.

The first replay had no cache hit. The remaining three reused 504 tokens.
On the final two cached requests the same answer took 258 ms with the
header suppressed and 1,258 ms with the default. These replays are
excluded from the comparison.

### Upload fix

The handler now sends `HTTP/1.1 100 Continue` when an HTTP/1.1 client
requests it and the handler is ready to read a nonempty or chunked body.
Host, authorization, origin and declared size checks run first. The final
response still uses HTTP/1.0 so closing the connection ends the stream.

On 2026-12-13 we replayed row 2051 on the RTX 8000 at 250 W with the
installed vision binaries and only the handler replaced. We checked the
request SHA-256 against the original. The table shows curl 8.14.1
`time_posttransfer` and `time_total` in milliseconds after warming on
row 44. The header order matches the earlier diagnostic.

| Request | Cached tokens | Upload complete | Complete response |
| --- | ---: | ---: | ---: |
| Default | 0 | 1.234 | 1,082.1 |
| Suppressed | 504 | 0.646 | 272.3 |
| Suppressed | 504 | 0.471 | 262.7 |
| Default | 504 | 1.042 | 261.8 |
| Default, streaming | 504 | 1.120 | 262.9 |

Both default requests received one interim reply. All four non-streaming
answers still read “Risk Science Center” after trimming. The stream
received the interim reply, emitted `[DONE]` and closed. This verifies
the upload fix on one page. The earlier eight-page means still include
the delay. The two replays used different engine binaries in separate
sessions, so their total times cannot isolate engine speed.

Tested handler Git blob `9054a8dd7bc4de2f0406d81891e15e57a36a432e`.
Private replay archive SHA-256
`c1f480b747ddbd7d74cd06acb5b2c54d80c5696099b88252228df95220ad94c1`.

### Deployed vision service

On 2026-12-13 we installed the handler from `3882a050b` on the
[vision service](turing-vision-opt-in.md). It kept the 4 GiB FFN cache,
FP16 image encoder and engine from the previous deployment. The earlier
eight-page test used a separate build with an 8 GiB cache ceiling.

We verified the SHA-256 of every JSON request against the first run,
including the warm-up. We used the same RTX 8000 at 250 W, llama.cpp
build, Q4_K_M weights, projector, settings, scoring and request order
described above. The text service stayed loaded. Each pass used a fresh
server process so neither engine could reuse encoded images. We excluded
the first warm-up request on each server. Times below include
the entire HTTP request in milliseconds, in run order.

| Validation row | llama.cpp 1 | Sandstone 1 | Sandstone 2 | llama.cpp 2 | Exact |
| ---: | ---: | ---: | ---: | ---: | --- |
| 44 | 1345.3 | 1059.8 | 1060.9 | 1348.8 | Yes |
| 713 | 1296.3 | 1012.5 | 1012.3 | 1343.4 | Yes |
| 1382 | 1304.5 | 1016.0 | 1017.1 | 1296.5 | No |
| 2051 | 1360.7 | 1028.6 | 1034.6 | 1362.2 | Yes |
| 2720 | 1388.6 | 1077.0 | 1080.4 | 1389.8 | No |
| 3389 | 1218.7 | 940.7 | 939.4 | 1225.6 | Yes |
| 4058 | 1340.9 | 921.4 | 915.9 | 1333.4 | Yes |
| 4727 | 1221.4 | 933.0 | 933.0 | 1203.3 | Yes |

Sandstone averaged **998.9 ms** per answer and llama.cpp **1,311.2 ms**.
Sandstone took **23.8% less time** and finished first on every page in both
passes. Medians were 1,014.3 and 1,337.2 ms. Both engines repeated the
same answers after trimming, scored 6/8 on each pass and reported the
same token counts as in the original table with zero prompt reuse.

The initial three passes averaged 1,285.2 ms (llama.cpp), 994.5 ms
(Sandstone) and 903.3 ms (Sandstone after model unload). They are
excluded from the table. [The encoder](../../serve/engine/vision.py)
retains image embeddings across model unloads. The second Sandstone
pass could reuse those embeddings even though it reported zero cached
prompt tokens. We restarted the vision service before each measured
Sandstone pass and used the last four consecutive passes for the comparison.

The largest request, row 2051, received `100 Continue` in both Sandstone
passes. It completed in 1.029 and 1.035 seconds, compared with 2.014 and
2.010 seconds in the earlier run. The separate upload replay above
isolates the handshake delay. Different engine builds and run times
also affect the overall means.

The [deployment notes](turing-vision-opt-in.md#large-image-uploads) give
the handler and engine hashes. The FP16 encoder SHA-256 was
`ca63acf09b61bfb809439e1db92c59da3eb814f29d591d3035b194c669a5f6d5`.
Private deployment and comparison archive SHA-256
`7897577d343a2f045f377f6836aee1c1a444c821f36ab518960499b72e7ac640`.

## Build and evidence

Use the [README build commands](../../README.md#build-and-settings) with
CUDA 13, Release, architecture 75, model target `qwen35` and tests off.
Text enabled `SANDSTONE_TURING_FFN_512` with `PROMPT_480` and `FFN_CACHE`
off. Vision reversed those three settings and used the FP16 encoder.
The first staging copy lacked the encoder's CMake option. We restored both
`tools/vision` files from the tested revision, rebuilt and checked the
actual CUDA compiler definitions before any Sandstone image request.

SHA-256 digests for the tested artifacts follow.

| Artifact | SHA-256 |
| --- | --- |
| Text engine | `8015f3ac004eccf7363fa011277f534dec558786936f4e1b858f62d5466fced2` |
| Vision engine | `0ad67701a987b88f0409dee880ad76c5de0690eaf09188cf08862a0d40b28675` |
| Vision helper | `5d1f75fd925d60613db485a65241e9697851be1c17e2c1545cc45a82cc967853` |
| llama.cpp image | `612cb22b23690341a28551b1c3d3401e7dd27d30cc66ec02b002e1a75c002081` |
| Repacked NVFP4 GGUF | `8afc0ac1d81cc1a6c6f54c645a24c41367850071f310b6179e965e9de7c09061` |
| Private run archive | `427df302bc5841287bb16a6095fcd095874e969dea1c322aa8af8999ec8a80bc` |

The archive includes run scripts, token inputs, output IDs, API responses,
timing records, request hashes and GPU samples. We checked it against the
original files before removing temporary builds and the RAM-backed GGUF.

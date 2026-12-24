# Qwen4-35B-A3B on the Quadro RTX 8000

## Reproduce the build

Build this experimental target in its own checkout because both Qwen3.8
and Qwen4 builds write `bin/basalt`.
Use the [Qwen4 NVFP4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/fde27ca96fb02865c677d689a453ae23e826ddfb)
for the commands below. The pack occupies about 32 GiB.

```sh
cmake -S . -B build-qwen4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DBASALT_MODELS=qwen4exp \
  -DBUILD_TESTING=OFF -DSANDSTONE_TURING_VISION_FP16=ON
cmake --build build-qwen4 --target basalt turing_qwen4_hc
build-qwen4/turing_qwen4_hc
```

The build keeps NVFP4 expert weights in the pack and uses the existing quantized matrix multiplication (MMQ) kernels for prompt experts. The GPU expands FP8 hyper-connection inputs to FP16 pairs and accumulates their products in FP32. The prompt attention kernel uses two warps per block. During FP16 decode, keys and values share the same storage at different stages.

Start the native stdin protocol from the checkout with the pack in the current directory. This is the engine process for a client, not an HTTP endpoint.

```sh
bin/basalt --serve --model Qwen4-35B-A3B-NVFP4.basalt \
  --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0 \
  --ple-io ram --short-read 0 --prefill 256
```

The original test added `--spec 0` and used CUDA 13.0 and CMake 3.31.12. All 16.9 GiB of expert weights fit in VRAM. The PLE table occupied 11,520,258,048 bytes of host RAM. The engine reported 7,239 MiB of VRAM free after loading alongside the existing services.

## DFlash2 drafting

On one RTX 8000, keep DFlash2 and prompt lookup enabled. The command
above uses both by default when the Qwen4 pack includes DFlash2.
The equivalent flags are `--drafter dflash2 --spec 4 --suffix-draft 3`.
The verifier checks an anchor and up to three drafts. When context repeats,
prompt lookup can extend that window to six tokens. Use `--suffix-draft 0`
to test DFlash2 alone or `--spec 0` to turn drafting off.

On the RTX 8000 at 250 W, one warm pass over 10 mixed text prompts
produced the same 573 greedy output tokens with `--spec 0` and with
`--drafter dflash2 --spec 4`. Total request time fell from 8.55 s to
6.77 s (20.8%). Nine prompts sped up, and the story took 2.8% longer.
Both runs used the same NVFP4 pack and the settings
above with `--ple-io direct`, temperature 0 and seed 42. The prompts
covered arithmetic, extraction, structured output, code, summarization
and short-form writing. This test covers greedy text at a 4,096-token
context.

### DFlash2 and llama.cpp, 2026-12-23

On repeat passes, Sandstone decoded 118.49 tokens/s with the defaults,
20.1% faster than the fastest llama.cpp setting tested. On the same
Sandstone pack, DFlash2 alone improved throughput by 45.0% over drafting
off. Prompt lookup brought the gain to 50.9%. It helped most on the
repetitive JSON prompt, from 150.54 to 173.85 tokens/s.

| ID | Engine and setting | First pass tokens/s | Repeat tokens/s | Mean repeat engine time | Repeat requests |
|---|---|---:|---:|---:|---:|
| S4 | Sandstone defaults | 112.68 | 118.49 | 2,262 ms | 12 |
| S4d | Sandstone DFlash2 alone | 109.39 | 113.82 | 2,350 ms | 12 |
| S0 | Sandstone drafting off | 72.91 | 78.52 | 3,357 ms | 12 |
| L3 | llama.cpp DFlash2, up to 3 drafts | 45.17 | 98.62 | 2,681 ms | 6 |
| L7 | llama.cpp DFlash2, up to 7 drafts | 71.50 | 72.06 | 3,635 ms | 12 |
| L0 | llama.cpp drafting off | 77.36 | 77.67 | 3,372 ms | 6 |

Each setting ran twice in a fresh process, first in the order L0, L3,
L7, S4, S4d, S0 and then in reverse. On both L3 launches, the first
essay stalled after about 240 tokens. Decode took 12.47 and 12.15 s,
then 3.18 and 3.19 s on repeats. The pattern suggests a one-time cost
per process. The logs don't establish its cause. We added two repeat
passes after the first two launches, so L0 and L3 have repeats from
only their second launch. The [96 request measurements](precision/qwen4-rtx8000.csv)
include both stalls and preserve run order.

Both engines ran on one Quadro RTX 8000 at 250 W under Linux x86-64
with driver 620.70.10. Other GPU services remained resident.

- Sandstone `75f2a06e8d0a8842326ad915f61f12dbcb8aad75` used the NVFP4
  pack above. Replace `--ple-io ram` with `--ple-io direct` and add
  `--expert-cache 10240 --expert-profile data/profiles/qwen4exp-40x256.prof`
  to keep all 10,240 experts on the GPU.
- llama.cpp `1579b02545274244eb159d204218d8dfab37baf0` used both
  [UD-IQ4_XS shards and the Q4_K_M drafter](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)
  with `llama-server --model SHARD_1 --ctx-size 4096 --parallel 1 --gpu-layers 99 --flash-attn on --cache-type-k f16 --cache-type-v f16 --threads 8 --no-cache-prompt`.
  L3 and L7 added `--spec-type draft-dflash2 --spec-draft-model DRAFTER --spec-draft-n-max N`
  with N set to 3 or 7. All 42 target layers and all six active draft
  layers ran on the GPU.

Each process warmed up once with 64 generated tokens on these input IDs.

```text
248045,846,198,657,279,6511,314,9338,11,1179,2873,799,11316,883,1754,314,1141,4097,1379,10919,57902,13,248046,198,248045,74455,198,248068,248069
```

Each timed pass sent the [benchmark](../data/bench) token IDs in order
from `conv.ids`, `struct.ids` and `prose.ids` to Sandstone's `BGEN` or
llama.cpp's `/completion` at temperature 0 and seed 42. Every request
generated 256 tokens with no prompt reuse. Throughput divides the pooled
255 decode intervals per request by total decode seconds. Engine time
includes the prompt and first token, excluding startup and transport.
First-token accounting differs between engines. On repeats S4 averaged
25.02 ms/window and 39.96 passes/s, S4d 22.86 ms and 43.74 passes/s.

The CSV hashes cover comma-separated decimal output IDs without a
trailing newline. All Sandstone settings matched for each prompt.
JSON matched across both engines. The explanation and essay differed
between engines and across llama.cpp settings. The different weight
quantizations limit this comparison to these deployments.

### Direct reads during drafting, 2026-12-21

With `--ple-io direct`, the engine starts reading the anchor token's
n-gram rows while DFlash2 finishes its draft. The verifier checks the row
keys before it uses the data. This change leaves `--ple-io ram` alone.

We compared Sandstone `9ff408847` (A) with the same revision plus
[Basalt `61a5d094a`](https://github.com/jesdga95/basalt/commit/61a5d094a0a8ca37a654e5d84d253746058430b8)
(B, source tree `7557ed7cb`). Both builds used Linux x86-64, CUDA 13.0.88
and one Quadro RTX 8000 at 250 W. All 10,240 experts stayed on the GPU.
Each run started a fresh engine with the same NVFP4 pack.

```sh
bin/basalt-bench --model Qwen4-35B-A3B-NVFP4.basalt --fixtures data/bench \
  -t conv --seed 42 -o json -- --max-context 4096 --kv fp16 --max-running 1 \
  --prompt-cache 0 --ple-io direct --short-read 0 --prefill 256 \
  --drafter dflash2 --spec 4 --expert-cache 10240 \
  --expert-profile data/profiles/qwen4exp-40x256.prof
```

| Decode metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Tokens/s | 101.844 | 102.797 | 103.035 | 102.343 |
| ms/window | 25.8104 | 25.5711 | 25.5121 | 25.6847 |
| Passes/s | 38.7440 | 39.1066 | 39.1970 | 38.9337 |

Mean decode throughput rose 0.81% on this fixture. All four runs generated
1,083 tokens in 412 windows and accepted 671 of 1,079 drafts. Startup took
63 seconds on A1 and 19–20 seconds thereafter, likely due to file caching.
The table excludes startup. A separate greedy check matched all 573 output
tokens across the ten prompts above. Total request time fell from 6.75 to
6.69 seconds, though the arithmetic prompt took 12 ms longer.

## Short comparison on 2026-12-13

One Quadro RTX 8000, 48 GB, 250 W, Linux x86-64. Both runs used a 4,096-token context, FP16 K/V, one active request, greedy sampling, seed 42, no prompt reuse and no drafting. Each prompt used Qwen4's empty thinking block `<think></think>` with no intervening whitespace. We sent the same token IDs to both engines.

- Sandstone used [Qwen4-35B-A3B-NVFP4.basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/fde27ca96fb02865c677d689a453ae23e826ddfb) with the initial native command plus `--spec 0`.
- llama.cpp build 12977 (`1579b0254`) used both [UD-Q4_K_M shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M) with `--ctx-size 4096 --parallel 1 --gpu-layers 99 --flash-attn on --cache-type-k f16 --cache-type-v f16 --threads 8 --no-cache-prompt`.

The two packs use different quantizations. The timings compare these deployments. They cannot isolate the effect of the engine or establish equal model quality.

One Spanish prompt warmed each engine. We then ran the following prompts twice in order, with a 32-token output limit.

1. Name the capital of France, then give one sentence about each of its five most famous landmarks.
2. List the squares of the integers 1 through 30 in order, as a JSON array with no explanation.
3. Translate Good morning into Spanish, then write a short story in Spanish that opens with that greeting.

| Prompt | Input tokens | Sandstone total ms, runs 1 / 2 | llama.cpp total ms, runs 1 / 2 | Same output IDs |
| --- | ---: | ---: | ---: | --- |
| France | 29 | 477.8 / 477.7 | 524.8 / 511.6 | Yes |
| Squares | 33 | 486.7 / 481.2 | 541.2 / 514.6 | Yes |
| Spanish | 29 | 477.9 / 477.5 | 498.5 / 496.5 | No |

| Median of six warm requests | Sandstone | llama.cpp |
| --- | ---: | ---: |
| Initial stage (ms) | 86.8 | 91.4 |
| Decode (tokens/s) | 79.27 | 73.71 |
| Total engine time (ms) | 477.9 | 513.1 |

Sandstone's native `BGEN` client summed prompt and first-token time from `DONE` and decode time from `BDONE`. llama.cpp's `/completion` endpoint reported `prompt_ms` and `predicted_ms`. Both decode rates count 31 intervals. Each total sums the two stages for one request before taking the median. First-token accounting differs between engines. These times exclude startup, queueing and transport. The first llama.cpp warm-up took 62 seconds and was excluded along with Sandstone's warm-up.

With the original short-read path and automatic prefill size, Sandstone took 759.9 ms at the median. Batching even these short prompts cut that by 37%. The earlier path also wrapped the arithmetic answer in Markdown. Keep the explicit flags above when reproducing this result.

Both engines translated the greeting as “Buenos días” but formatted and continued the story differently. In two separate greedy checks both returned exactly `391` for 17 × 23 and extracted `VIOLET-783154`. The two checks and the four matching 32-token sequences are a smoke test. They do not measure broader accuracy.

The Turing checks covered expert decode parity, NVFP4 prompt MMQ,
hyper-connections and sparse attention. Long contexts and sustained API
serving remain open. The short image API test below used the same build.

## Text accuracy and reasoning

On 2026-12-14 we ran 30 questions covering arithmetic, code evaluation,
extraction, reasoning and answers from a short source passage. Sandstone
used the NVFP4 pack and native settings above, temperature 0 and seed 42.
The baseline had thinking off and a 32-token cap. The second pass used
Qwen4's low reasoning effort with a 512-token cap. Every response reached
its final answer. The separate warm-up was excluded from each pass.

| Mode | Correct answer | Exact requested format | Median generated tokens | Median native request |
| --- | ---: | ---: | ---: | ---: |
| Thinking off | 25/30 | 20/30 | 3.5 | 141 ms |
| Low-effort thinking | 30/30 | 29/30 | 23 | 388 ms |

We scored the supplied answer separately from whether the reply followed
the requested format. With thinking off and a 128-token cap, retrying just
the five misses recovered one truncated word problem. Low effort recovered
all five. The only formatting miss in the full low-effort pass was
`**207**` in place of `207`.

For chat requests, set the top-level `reasoning_effort` field to `"low"`
and leave enough `max_tokens` for the reasoning and the answer. The native
test rendered Qwen4's low-effort system turn and opened the thinking block.
Use low effort for work that benefits from intermediate steps. The
median latency on this sample rose by 247 ms.

Seppia with Seal2 and llama.cpp with MTP each got 25/30 with thinking off
on the same questions. Both used the same UD-IQ4_XS GGUF files. Sandstone
used NVFP4, and its rendered prompts matched llama.cpp's token counts.
This comparison covers the three configurations with thinking off.

## Vision on Turing

The Qwen4 pack includes its projector. The dynamic encoder borrows slots
from the expert cache while it encodes an image. With the Python server
dependencies installed, start the tested vision configuration from the
checkout as follows.

```sh
bin/basalt serve Qwen4-35B-A3B-NVFP4.basalt --vision dynamic \
  --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0 \
  --spec 0 --ple-io ram --short-read 0 --prefill 3072
```

In the tested build, `--prefill 256` reserved 186 borrowable slots.
The first image at roughly 512 tokens needed 580. `--prefill 2048`
handled that image and ran out of borrowable slots at the higher
resolution. The entire two-resolution check passed with `--prefill 3072`.

The dynamic encoder derives the number of image tokens from the image
dimensions. For a budget of `B` tokens and a source of width `w` and
height `h`, the test used a scale of `sqrt(1024 * B / (w * h))`.
We multiplied both dimensions by this scale, rounded them down to
multiples of 32 and resized with Lanczos before sending the PNG.
This preserves nearly the same aspect ratio and fits the budget.
The per-request `image_max_tokens` field applies to the Qwen3.8 resident
encoder. For this Qwen4 configuration, choose the resolution before uploading.

The paired test on 2026-12-14 used DocVQA validation rows 267, 802, 1337,
1872, 2407, 2941, 3476, 4011, 4546 and 5081 from `mm-eval/DocVQA` revision
`1793c0ae6e2858b2d41834558dac59b35d507d17`. We excluded a separate warm-up
page, alternated the order of the two budgets across pages and disabled
thinking and drafting. Responses had a 64-token cap, temperature 0 and
seed 42. We accepted any published answer after lowercasing and
normalizing whitespace.

| Image budget | Median image tokens | Exact matches | Median complete HTTP response |
| --- | ---: | ---: | ---: |
| About 512 | 487 | 7/10 | 1.24 s |
| About 1,024 | 1,004 | 8/10 | 1.98 s |

At the larger budget, one additional reply contained the right project
name in a longer explanation and failed exact match. The model gave
October for a September date at both budgets. The same pages previously
scored 8/10 for llama.cpp and 5/10 for Seppia Seal2 hybrid with a 512-token
cap. Those runs used UD-IQ4_XS and the engines' own image resizing,
so the results compare the configurations as served.

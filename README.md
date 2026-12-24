# Basalt for Turing (codename Sandstone)

**Sandstone is the codename for this Turing port of [Basalt](https://github.com/jesdga95/basalt).**
We developed and tested it on **one NVIDIA Quadro RTX 8000 48 GB**
(Turing, compute capability 7.5, `sm_75`) under Linux x86-64.
The binaries, build targets and model packs keep their Basalt names.

**[Sandstone v0.4.0](https://github.com/Wixely/Basalt-Turing/releases/tag/sandstone-v0.4.0)**
is a Turing prerelease based on Basalt 0.11.0. Choose a [Docker image](#docker)
for Qwen3.8 or Qwen4, or [build from source](#linux-quick-start). Supply
your own model pack. The upstream downloads below target other GPUs.

The [web console](docs/console.md) supports chat, configuration changes
and benchmarking. The Requests monitor shows status and performance
metrics and omits conversation content.

[Linux quick start](#linux-quick-start) · [Quality settings](#quality-settings) ·
[Text benchmarks](#text-generation) · [256K context](#256k-context) ·
[Vision benchmarks](#vision) · [Docker](#docker) · [Build and settings](#build-and-settings) ·
[Upstream Basalt](#upstream-basalt)

## What works on the RTX 8000

| Model | Tested on Linux x86-64 | Build target |
| --- | --- | --- |
| Qwen3.8-27B | Text and chat, multi-token prediction (MTP), image questions and image checkpoint reuse. A separate text benchmark processed nearly 256K input tokens. | `qwen35` |
| [Qwen4-35B-A3B](docs/sandstone-qwen4.md) | Experimental text and image question answering. For compatible packs on one RTX 8000, keep [DFlash2 and prompt lookup](docs/sandstone-qwen4.md#dflash2-drafting) enabled by default. | `qwen4exp` |

Qwen3.8 vision uses a [separate opt-in API](docs/architecture/turing-vision-opt-in.md)
with one request at a time. The [Turing backend notes](docs/architecture/turing.md)
cover the GPU dense path and host embeddings. The [precision checks](docs/precision/turing-prompt-half.md)
include 25,500 scored Qwen3.8 text positions against BF16 and report
the numerical outliers and changes in greedy output.

Blackwell remains the reference implementation. The historical RTX 8000
results come from the revisions listed in their benchmark notes.

### Upstream integration check

On 2026-12-14 we built both Turing targets on Linux with CUDA 13.0.88 and
compared integration engine `006ccb7a2` against Sandstone `579286573`.
Both used the same NVFP4 packs on the RTX 8000 at 250 W, with a 4,096-token
context, FP16 KV, one request at a time, and prompt caching off. Qwen3.8
text used `--spec 4`. Qwen4 used `--spec 0 --prefill 3072`. Requests
used temperature 0, seed 42, and reasoning off. The vision runs used the
resident Qwen3.8 encoder and the dynamic Qwen4 encoder with matched image sizes.

| Warm requests | Metric | Sandstone | Integration | Matching answers |
| --- | --- | ---: | ---: | ---: |
| Qwen3.8 text with MTP | Decode tokens/s | 65.94 | 65.55 | 4/4 |
| Qwen4 text | Decode tokens/s | 80.41 | 79.09 | 4/4 |
| Qwen3.8 vision, ~512 image tokens | Median wall time | 1,163 ms | 1,159 ms | 3/3 |
| Qwen3.8 vision, ~1,024 image tokens | Median wall time | 1,617 ms | 1,614 ms | 3/3 |
| Qwen4 vision, ~512 image tokens | Median wall time | 1,082 ms | 995 ms | 3/3 |
| Qwen4 vision, ~1,024 image tokens | Median wall time | 1,573 ms | 1,489 ms | 3/3 |

Decode rates pool the generated tokens and decode time across four prompts
per model. Each vision row uses three DocVQA images, with warm-up requests
excluded. On both revisions, exact matches rose from 1/3 to 3/3 for Qwen3.8
and from 2/3 to 3/3 for Qwen4 at the higher budget. The affected Blackwell
targets compiled for `sm_120`.

## Quality settings

### Qwen4 text reasoning

For arithmetic, code and other tasks where the answer needs a reasoning
step, set `"reasoning_effort": "low"` on the chat request. The test
allowed `"max_tokens": 512` so there was room for the reasoning and the
answer. For simple extraction or short replies, keep thinking off when
latency matters.

| Sandstone Qwen4, 30 short questions | Correct answer | Exact format | Median native request |
| --- | ---: | ---: | ---: |
| Thinking off, 32-token cap | 25/30 | 20/30 | 141 ms |
| Low-effort thinking, 512-token cap | 30/30 | 29/30 | 388 ms |

Retrying the five misses with thinking off and a 128-token cap fixed
one truncated answer. Low-effort thinking fixed the remaining four and
kept the other 25 answers correct. The median rose from 3.5 to 23 generated
tokens. These are short, hand-scored questions. The
[Qwen4 notes](docs/sandstone-qwen4.md#text-accuracy-and-reasoning) give the
settings and comparison with llama.cpp and Seppia.

### Document images

Use about 512 image tokens for routine images and try 1,024 for fine print
or dense tables. On ten DocVQA pages, raising the budget recovered two
Qwen3.8 transcription errors and gave the requested form of another answer.
Qwen4 recovered one exact match and correctly named another answer with
extra explanation.

| Sandstone model | ~512 image tokens | ~1,024 image tokens |
| --- | ---: | ---: |
| Qwen3.8-27B | 6/10 · 1.06 s | 9/10 · 1.60 s |
| Qwen4-35B-A3B | 7/10 · 1.24 s | 8/10 · 1.98 s |

Scores use exact match after case and whitespace normalization. Times
are median complete HTTP responses after warm-up.

- **Qwen3.8 resident vision.** Start the encoder with
  `--image-max-tokens 1024 --image-default-tokens 512`. Set the top-level
  request field `"image_max_tokens": 1024` when the document needs more detail.
  See the [vision API setup](docs/architecture/turing-vision-opt-in.md).
- **Qwen4 dynamic vision.** Start with `--vision dynamic --prefill 3072`.
  The encoder borrows expert-cache space reserved by the prefill
  allocation. The dynamic encoder takes the size from the input image.
  Resize while preserving its aspect ratio to about 0.52 or 1.05
  megapixels for the budgets above. See the [tested Qwen4 setup](docs/sandstone-qwen4.md#vision-on-turing).

## How fair is the llama.cpp comparison?

### Qwen3.8 benchmark setup

In the [Qwen3.8 comparison](docs/architecture/turing-current-comparison.md),
Sandstone decoded **64.12 tokens/s** with MTP. llama.cpp reached **39.23**
with the same NVFP4 weights and **51.73** with the installed Q4_K_M model.

| Warm decode, tokens/s | Sandstone NVFP4 | llama.cpp NVFP4 | llama.cpp Q4_K_M |
| --- | ---: | ---: | ---: |
| Up to three drafts | **64.12** | 39.23 | 51.73 |
| Drafting off | **28.92** | 25.45 | 25.16 |

We ran four prompts twice per configuration, with 39–792 input tokens
and 32 output tokens each. Sandstone used the optional 512-row text build.
With identical weights the lead was **63.5% with MTP** and **13.6% without**.
Three of four outputs matched in each mode. On those three the leads
were 52.9% and 13.5%. The near-256K result below comes from an earlier build.
Sandstone counts the current token in its verification width, so
`--spec 3` permits up to two drafts.

The tests compare Qwen3.8-27B on the same GPU at **250 W**. Sandstone
uses a QUASAR NVFP4 pack. For the 32- and 64-token comparisons we repacked those
same weights into GGUF for llama.cpp. The longer text and image tests
used a Q4_K_M GGUF for llama.cpp. Both engines use GPU dense layers, FP16 key and value caches, one
request at a time and no expert tiers. Sampling used temperature
0, seed 42 and normal end-of-sequence handling. No timed request reused
prompt tokens. The model weights, arithmetic and generated answers can differ.

The main text tables and NVFP4 comparison used ABBA order. In a separate
[shared Q4/Q6 test](docs/architecture/turing-q8-comparison.md#identical-weights-across-engines),
experimental Sandstone trailed by 10.4%. That test and the earlier 30-page
vision comparison ran once per configuration. The latest eight-page
vision comparison used ABBA order.

### Qwen4 benchmark setup

Across six warm 32-token requests with drafting off, Sandstone reached
**79.27 tokens/s** with NVFP4 and llama.cpp reached **73.71** with
UD-Q4_K_M. Both received the same token IDs. The results include the
effect of using different weight quantizations. Qwen4 accuracy and
vision used separate workloads.
See the [Qwen4 build and benchmark notes](docs/sandstone-qwen4.md).

## Text generation

### Same NVFP4 weights, MTP enabled

Warm decode on 2026-12-13 with a 4,096-token context and up to three
drafts per engine. Each request generated 64 tokens. Rates count the
63 intervals after the first token and exclude loading and prompt time.

| Workload | Sandstone tokens/s | llama.cpp tokens/s | Gain |
| --- | ---: | ---: | ---: |
| Structured | 76.27 | 47.53 | +60.5% |
| Conversation | 54.15 | 32.58 | +66.2% |
| C# and SQL prompts | 60.76 | 38.54 | +57.6% |
| Mixed JSON | 63.88 | 41.29 | +54.7% |
| Combined | **62.80** | **39.25** | **+60.0%** |

The [run details and output checks](docs/architecture/turing-nvfp4-code-json.md)
cover all eight requests. Code and JSON outputs matched at the cutoff.
They were too short to test compilation or JSON validity.

### Different weights, 256 generated tokens

Warm decode in **tokens/s**, higher is better. Each row uses a 4,096-token
context and counts 255 intervals after the first of 256 output tokens.
Prompt processing, startup and the first token are outside this metric.

| Input | Sandstone, MTP off | llama.cpp, MTP off | Sandstone, MTP on | llama.cpp, MTP on |
| --- | ---: | ---: | ---: | ---: |
| Conversation, 39 tokens | 29.00 | 25.39 | 50.55 | 42.56 |
| Prose, 20 tokens | 29.00 | 25.39 | 48.82 | 41.80 |
| Longer prompt, 1,954 tokens | 28.36 | 25.20 | 50.12 | 42.63 |
| Structured output, 99 tokens | — | — | 72.31 | 64.95 |

Compare engines **within** each pair of columns. The [plain decode runs](docs/architecture/turing-final-comparison.md)
used `6946d430` on 2026-12-08. The [matched MTP runs](docs/architecture/turing-q8-comparison.md)
used `4d10fb148` on 2026-12-12 with three drafts per engine at most.
Each cell covers four measured requests across two fresh processes.
The same idle text service stayed resident within each comparison.

Across the 16 MTP requests per engine, Sandstone spent 75.54 seconds
decoding versus 88.01 for llama.cpp. That works out to **54.01 versus
46.36 tokens/s** for this mix. The [same-weight control](docs/architecture/turing-q8-comparison.md#does-quantization-explain-the-gain)
measured 44.42 tokens/s on the previous Sandstone build. The text service normally uses two drafts.
In the [2026-12-12 four-request NVFP4 comparison](docs/architecture/turing-nvfp4-comparison.md#how-much-did-mtp-help),
MTP raised Sandstone from 29.05 to 59.00 tokens/s and llama.cpp from 25.55 to 38.74.

## 256K context

The [2026-12-10 measurement](docs/architecture/turing-prompt-half-256k.md)
used Sandstone `575f2b540` and llama.cpp with MTP enabled on both.
Times are mean **seconds** from two fresh processes per engine, lower is
better. Startup ends at readiness and is excluded from request time.

| Stage | Sandstone | llama.cpp |
| --- | ---: | ---: |
| Launch to ready | 15.945 | 32.149 |
| Request to first token | 657.863 | 1,170.624 |
| Remaining 255 tokens | 12.979 | 19.245 |
| Complete request | **670.841** | **1,189.869** |

Both received the same 261,880 pretokenized IDs and returned 256 tokens.
Complete times in run order were 670.825, 1,189.908, 1,189.829 and 670.858 s.
Most of the difference came before the first token. Sandstone used native
IPC and 4,096-row chunks. llama.cpp streamed over loopback HTTP with
2,048 logical and 512 physical batch sizes. Sandstone allowed two drafts
and llama.cpp three. There was no warm-up or resident text API. Filesystem caches
remained in place. Each engine repeated its own output, but the outputs differed.
An [earlier test with MTP off](docs/architecture/turing-256k-comparison.md) took 965.40 s
versus 1,124.04 s. The Sandstone build also changed between tests.

## Vision

The [quality settings](#document-images) show the speed and accuracy
trade-off when increasing the image budget on both Qwen3.8 and Qwen4.
The historical comparisons below use Qwen3.8-27B.

On 2026-12-13 the [deployed vision service](docs/architecture/turing-current-comparison.md#deployed-vision-service)
averaged **999 ms per answer** versus **1,311 ms for llama.cpp Q4_K_M**
on eight DocVQA pages. Sandstone took **23.8% less time** and finished
first on all eight pages in both passes. Both engines scored **6/8**
and returned the same answers after trimming whitespace.

Each pass used a fresh process and a separate warm-up image. The
[upload fix](docs/architecture/turing-current-comparison.md#upload-fix)
removed a one-second wait on the largest request. The engines used
different weights. These eight pages differ from the 30 questions below.

On 2026-12-12 the [earlier 475-row build](docs/precision/turing-vision-475.md)
served 30 DocVQA questions, followed by llama.cpp. Sandstone finished first
on all 30. The [per-question results](docs/precision/turing-docvqa30.csv)
include validation indices, timings, token counts and exact-match scores.
On the 27 pairs with equal output lengths, Sandstone took 26.3% less time.

| Warm DocVQA requests | Sandstone | llama.cpp |
| --- | ---: | ---: |
| Mean complete HTTP time | **1,060.8 ms** | **1,427.9 ms** |
| Median complete HTTP time | 1,026.6 ms | 1,399.3 ms |
| Mean reported prompt time | 736.3 ms | 1,089.3 ms |
| Mean reported generation time | 179.2 ms | 203.2 ms |
| Total output tokens | 186 | 183 |
| Normalized exact matches | 25/30 | 24/30 |

The client timed each non-streaming POST through the complete response.
Internal timers cover different work in each engine. Compare HTTP time
for the whole request. One separate photograph warmed each process.
Sandstone loaded lazily, while llama.cpp loaded its model before the warm-up.
The excluded first requests took 22.4 and 44.0 s respectively.

We selected zero-based rows `floor((i + 0.5) * 5349 / 30)` for `i = 0..29`
from `mm-eval/DocVQA` validation revision `1793c0ae6e2858b2d41834558dac59b35d507d17`.
Both clients sent the same question followed by a newline and
`Answer with a short phrase only.`, then the same inline JPEG. All 30 image
hashes and prompt lengths matched. Eight pages helped tune the 475-row
cutoff, so this sample overlaps development data.

We lowercased each answer, collapsed whitespace and accepted any published
match. This differs from official DocVQA scoring. The only score difference
was punctuation on validation row 2407. Both engines read the same four
items. Sandstone used hyphens and llama.cpp used commas.

Other checks show why task and resolution matter.

- [MMStar](docs/architecture/turing-mmstar30.md) gave both engines 20/30.
  A [later Sandstone build](docs/precision/turing-vision-final-mmstar.md) repeated all 30 answers.
- On [three TextVQA photos](docs/architecture/turing-vision-textvqa10.md#fused-prompt-build-against-installed-llamacpp)
  an earlier fused build took 30.16% less time but scored 2/3 versus 3/3.
- On [ten selected difficult documents](docs/precision/turing-vision-fusion-quality.md#high-resolution-document-check)
  Sandstone scored 5/10 at 512 image tokens and 9/10 at 1,024. The
  ten-page quality settings comparison above uses a different selection.

## Linux quick start

This quick start builds Qwen3.8. For Qwen4, follow the
[Qwen4 build guide](docs/sandstone-qwen4.md#reproduce-the-build) in a
separate checkout of the same tag. Both builds write `bin/basalt`.

Use an x86-64 Linux host with a Quadro RTX 8000, a compatible NVIDIA
driver, CUDA Toolkit 13.0, GCC 13, CMake 3.24 or newer, Ninja, Git and
uv. The model alone takes about 21.2 GB on
disk. The download command uses the Hugging Face CLI (`hf`).

```sh
git clone --branch sandstone-v0.4.0 --depth 1 https://github.com/Wixely/Basalt-Turing.git
cd Basalt-Turing
uv sync --frozen
hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt \
  --revision 10c9a90e0bf9e0809c37ae439c735647b835b74e --local-dir models
MODEL="$PWD/models/Qwen3.8-27B-QUASAR-NVFP4.basalt"
echo "5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba  $MODEL" | sha256sum -c -
```

Check that the file passes verification. If you have this pack already,
set `MODEL` to its absolute path and skip the download. Build the engine
and encoder together for the tested text and image configuration.

```sh
cmake -S . -B build-turing -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DBASALT_MODELS=qwen35 -DBUILD_TESTING=OFF \
  -DSANDSTONE_TURING_VISION_FP16=ON -DSANDSTONE_TURING_PROMPT_480=ON \
  -DSANDSTONE_TURING_FFN_CACHE=ON
cmake --build build-turing --target basalt basalt-vision --parallel 4
```

For a native MTP check, the following prompt means “The capital of
France is”. The first generated token was `T 11751` (“ Paris”).

```sh
echo '760,6511,314,9338,369' > input.tokens
bin/basalt --model "$MODEL" --tokens-file input.tokens --spec 4 \
  --max-context 4096 --kv fp16 --max-running 1 --max-new 16
```

For chat and images, start the loopback API with one slot and drafting
off. The first request loads the model. The service releases GPU memory
after 60 idle seconds.

```sh
cat > sandstone.json <<EOF
{
  "version": 2,
  "models": [{
    "model": "$MODEL", "alias": "sandstone-qwen38-27b",
    "spec": 0, "max-context": 4096, "kv": "fp16", "max-running": 1,
    "vision": "0", "image-max-tokens": 1024, "image-default-tokens": 512,
    "image-media-only-checkpoint": true
  }],
  "server": {"host": "127.0.0.1", "port": 8080}
}
EOF
bin/basalt serve --python "$PWD/.venv/bin/python" --config sandstone.json \
  --lazy --idle-unload 60 --min-free-vram-mib 24000
```

If you often switch between chats, add `--chat-cache` to the launch
command or set `"chat-cache": true` in the model entry. Each engine
can keep up to 12 conversations in 6 GiB of pinned system RAM while
loaded. The preset is off by default. Use `--no-chat-cache` to turn
off a preset from the config file. Explicit cache flags still apply.
See the [multi-turn measurements](docs/architecture/turing-format-trials/cache.md#longer-histories-and-varied-tasks)
for timing and output differences.

In another terminal, try a short request.

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"sandstone-qwen38-27b","messages":[{"role":"user","content":"What is the capital of France? Reply with the city name only."}],"temperature":0,"seed":42,"reasoning_effort":"none","max_tokens":12}'
```

## Docker

The [Sandstone container package](https://github.com/Wixely/Basalt-Turing/pkgs/container/basalt-turing)
provides Linux x86-64 images for the RTX 8000 (Turing, `sm_75`).
The tags below track the latest builds. For a reproducible installation,
use the image digests in the [v0.4.0 release notes](https://github.com/Wixely/Basalt-Turing/releases/tag/sandstone-v0.4.0).

```sh
docker pull ghcr.io/wixely/basalt-turing:qwen35
docker pull ghcr.io/wixely/basalt-turing:qwen4
```

You can also build from the repository root. The default image has Qwen3.8
text and FP16 vision.

```sh
docker build -t sandstone:qwen35 .
docker build --build-arg BASALT_MODELS=qwen4exp -t sandstone:qwen4 .
```

Each Turing image contains one model backend. To build for a Blackwell
desktop GPU, use `--build-arg CMAKE_CUDA_ARCHITECTURES=120`.

With NVIDIA Container Toolkit configured, put the v2 server config in
`docker-data/basalt_config.json` and the model pack in `models/`. Set the
config's `model` to the path inside the container (for example
`/models/qwen3.8-27b.basalt`) and keep `server.port` at 8080 for this command.

```sh
docker run --rm --gpus all -p 127.0.0.1:8080:8080 \
  -v "$PWD/docker-data:/data" -v "$PWD/models:/models:ro" ghcr.io/wixely/basalt-turing:qwen35
```

## Build and settings

The test host runs Debian 13 on an AMD Ryzen 9 7945HX. The RTX 8000 reports
46,080 MiB with ECC enabled. Driver 620.70.10 was installed at review.
Clocks were unlocked. Sandstone used CUDA 13.0.88, GCC 13.3 and Ninja.
For a conservative text-only build, omit the `SANDSTONE_TURING_PROMPT_480`
and `SANDSTONE_TURING_FFN_CACHE` options in a fresh build directory.
`PROMPT_480` retains its original name but starts at 475 rows. The
[updated vision service](docs/architecture/turing-vision-opt-in.md#q8-and-loader-update)
keeps the previous 4 GiB cache cap and separate FP16 encoder. The commands
above allow [up to 8 GiB](docs/precision/turing-vision-ffn-cache.md#larger-admission-aware-cache).
The service notes explain how to reproduce the smaller cap.

For an experimental Turing text build, replace the two vision prompt
options in the quick start with `-DSANDSTONE_TURING_FFN_512=ON`. In an existing build
directory, explicitly set `SANDSTONE_TURING_PROMPT_480` and
`SANDSTONE_TURING_FFN_CACHE` to `OFF`. This lowers the FP16 cutoff for
NVFP4 feed-forward products from 1,024 to 512 prompt rows. Decode and
other projections keep their existing arithmetic.

On the RTX 8000 at 250 W, the [two-draft comparison](docs/architecture/turing-medium-prompt.md#two-draft-chat-and-code-check)
measured 19.0% less prompt time across six affected requests. All six
short answers matched. The [precision checks](docs/precision/qwen38-27b.md#turing-512-row-prompt-option)
found changes in next-token predictions. The option defaults to off.

| Parameter | Sandstone | llama.cpp build 12977 (`1579b0254`) |
| --- | --- | --- |
| Model | [Qwen3.8-27B QUASAR NVFP4 pack](docs/architecture/turing-model.md#model-and-command), host embeddings | Qwen3.8-27B Q4_K_M GGUF, embedded MTP tensors, separate vision projector |
| Text base | `--max-context 4096 --max-running 1 --kv fp16 --prompt-cache 0` | `--ctx-size 4096 --parallel 1 --gpu-layers 99 --flash-attn on --cache-type-k f16 --cache-type-v f16 --threads 8 --no-webui` |
| Text drafting | `--spec 1` off, `--spec 4` matched MTP, `--spec 3` at 256K | Off or `--spec-type draft-mtp --spec-draft-n-max 3 --metrics` |
| 256K overrides | `--max-context 262144` | `--ctx-size 262144 --no-context-shift` |
| DocVQA server | One 4,096-token slot, FP16 K/V, `spec=0`, GPU 0, media-only checkpoints, 512 image tokens by default, 1,024 maximum | Same 4K base plus `--mmproj PROJECTOR.gguf --spec-type none --image-min-tokens 64 --image-max-tokens 512 --no-cache-prompt --no-context-shift --metrics` |
| DocVQA client | Loopback `/v1/chat/completions`, `max_tokens=64`, `reasoning_effort=none` | Same JSON body, including temperature 0 and seed 42 |

The text API stayed idle and resident for both vision runs. Sandstone used
`--lazy --idle-unload 60 --min-free-vram-mib 24000`. The [model and container hashes](docs/architecture/turing-comparison.md#configuration-and-provenance)
identify the text inputs. The installed llama.cpp projector checked on 2026-12-12 had SHA-256
`b3a864b6ba94e38dca0c904b1a5cca118b1e99f2eee3fb0de2d82faf41d55280`.

## Upstream Basalt

The original README follows. Its Blackwell requirements, quick start and
model list describe upstream Basalt. The MIT licence, copyright notices
and third-party acknowledgements remain in place.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B** (opt-in), **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano** and **Muse Glimmer 1.5**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basaltllm.com](https://basaltllm.com).

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

Installing a release for the first time? Follow the [step-by-step installation guide](docs/install.md).

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64 or Arm64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start

Either unpack a prebuilt archive (Linux and Windows, x64 and Arm64) from a
[release](https://github.com/jesdga95/basalt/releases) and make the server's Python environment in its folder with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

Use a **v0.8.0 or newer** prebuilt archive for the commands below. Replace `X.Y.Z` and the platform with the
folder name you unpacked. Run `uv sync` in the folder containing `pyproject.toml`, `uv.lock` and `serve/`.
If uv cannot find `pyproject.toml`, check whether you are inside `bin/` or one level above the extracted folder.

The v0.7.3 archive ships `requirements.txt`. Follow the [v0.7.3 instructions](https://github.com/jesdga95/basalt/blob/v0.7.3/README.md#quick-start)
for that release or extract the newer archive into a fresh folder. Copying individual files from main mixes versions.

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12-3.14 if the machine has none
```

Or build from source, which also makes `.venv` (and fetches uv when it is not installed):

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
cmake --workflow --preset release       # default models: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

Qwen3.6-35B-A3B is deprecated and requires `-DBASALT_MODELS=qwen35moe`. The following example builds only its successor’s architecture, `qwen4exp`.

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp
cmake --build --preset release
```

The preset builds with Ninja on Linux and with Visual Studio on Windows, so no Developer prompt is needed. A build of
some models only, the tests, or a generator of your own: [building](docs/building.md).

Then check the machine. `basalt doctor` names each missing piece (driver, GPU, cuBLAS, Python packages) in one line with
its fix, and warns when FFmpeg is missing for video; `basalt serve` runs the same checks before it starts. The Windows archive needs the CUDA 13 cuBLAS DLLs at
run time: download a CUDA 13 `libcublas` zip from NVIDIA's redist folder
(`https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/`, or `windows-arm64/` on Arm64)
and copy `bin\x64\cublas64_13.dll` and `bin\x64\cublasLt64_13.dll` (`bin\arm64\` on Arm64) beside `basalt.exe` (or put
that folder on `PATH`), or install the CUDA 13 toolkit; `doctor` names the cuBLAS DLL it could not load:

```sh
bin/basalt doctor
```

On Windows, run `.\bin\basalt.exe doctor` from PowerShell.

This example uses one Blackwell card. From the Basalt folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis packs use Hadamard-rotated trellis coding with mixed-bitrate allocation (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints (measured weights, sizes, and BF16 KLD comparisons in [precision](docs/precision/index.md)): per-expert (`v8`) for [DeepSeek-V4.1-Flash](docs/precision/deepseek41.md#1214-stq-packs) (`1214` 1.75 to 3.25 bpw and `1017`; single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`) and [Qwen4-35B-A3B](docs/precision/qwen4-35b-a3b.md#stq-packs) (`v3` 2.00 to 4.00 bpw for 6 to 24 GB single GPUs), and dense per-projection (`PAIR1`) for [Muse Glimmer 1.5](docs/precision/museglimmer.md#stq-packs) (2.00 to 3.50 bpw MLP / 2.50 to 4.00 bpw attention for 12 to 24 GB single GPUs and multi-GPU `--gpu-mode split`), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and Muse Glimmer 1.5 read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash and Mistral 5 Nano do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
left a [tip](https://github.com/sponsors/jesdga95).

## License

MIT, see [LICENSE](LICENSE).

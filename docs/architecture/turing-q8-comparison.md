# Three-draft MTP on the Quadro RTX 8000

Measured 2026-12-12. Review 2026-12-19. Owner agent.

## What we compared

Sandstone used the runtime sources at `4d10fb148`, including
[aligned Q8 reads](../precision/turing-q8-verification.md) and
[buffered model loads](turing-model-reload.md). llama.cpp used build
12977 at `1579b0254`. Both ran Qwen3.8-27B on the same 48 GB card at
250 W. The idle text API stayed resident. The vision model was unloaded.
See [build and settings](../../README.md#build-and-settings) for the host,
compiler and model formats.

| Setting | Sandstone | llama.cpp |
| --- | --- | --- |
| Input | Native `BGEN` with token IDs | Loopback `/completion` with token IDs |
| Model | QUASAR NVFP4, host embeddings | Q4_K_M GGUF, embedded MTP |
| Draft limit | `--spec 4` counts the current token | `--spec-type draft-mtp --spec-draft-n-max 3` |
| Context and slots | `--max-context 4096 --max-running 1` | `--ctx-size 4096 --parallel 1` |
| Cache | `--kv fp16 --prompt-cache 0` | `--cache-type-k f16 --cache-type-v f16`, `cache_prompt=false` |
| Other | Release, sm_75, qwen35, 475-row path and FFN cache off | `--gpu-layers 99 --flash-attn on --threads 8 --no-webui --metrics` |

Each process served a structured warm-up, then two requests per row in
table order. We used the same pretokenized prompts with leading ID 42 for
warm-up and 43 then 44 for each measured pair. Temperature was zero, seed
42 and the limit 256 tokens with normal EOS handling. The draft cap was
three for both engines. Actual draft counts and acceptance can differ.

## Warm decode

| Input, tokens | llama.cpp A1 | Sandstone B1 | Sandstone B2 | llama.cpp A2 | Sandstone mean | llama.cpp mean | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Structured, 99 | 65.13 | 72.27 | 72.34 | 64.77 | 72.31 | 64.95 | +11.3% |
| Conversation, 39 | 42.60 | 50.51 | 50.59 | 42.52 | 50.55 | 42.56 | +18.8% |
| Prose, 20 | 41.80 | 48.83 | 48.81 | 41.79 | 48.82 | 41.80 | +16.8% |
| Longer prompt, 1,954 | 42.69 | 50.13 | 50.11 | 42.56 | 50.12 | 42.63 | +17.6% |

Rates count the 255 intervals after the first token. We divided 255,000
by each engine's decode time in milliseconds (`BDONE` or `predicted_ms`)
and averaged the rates. The percentage uses llama.cpp as the denominator.
This excludes loading, prompt evaluation, first-token generation and
client transport. The different weights and continuations affect draft
acceptance, so these numbers compare the two configurations. They cannot
establish equal accuracy or isolate how much time a kernel saved.

The [December 8 test](turing-wide-mtp.md) used two Sandstone drafts in
its main comparison. Even at three drafts it measured 54.23 tokens/s on
structured output. That historical result used an earlier build. The
[Q8 tests](../precision/turing-q8-verification.md) isolate the change
against a closer baseline.

Each engine produced 4,080 timed tokens across the 16 measured requests.
Sandstone took 75.543 s and llama.cpp 88.010 s. Dividing tokens by total
decode time gives 54.01 versus 46.36 tokens/s, **16.5% more throughput**
or **14.2% less decode time**. This aggregate gives each request the
same token budget. Workload frequency in a real service may differ.

## Checks and limitations

All 32 measured requests used identical input IDs within their pairs,
reused zero prompt tokens and returned 256 tokens. Each engine repeated
its own outputs in its second process. Both Sandstone runs also matched
all eight saved token sequences from the reload test. The rebuilt binary
had a different hash, so we repeated the two-chunk BF16 check. All 510
rows matched the [Q8 results](../precision/turing-q8-verification.md)
byte for byte. We did not score llama.cpp against BF16 here.

Peak sampled GPU temperature was 52.69 °C. One-second samples showed no
software thermal slowdown. Total device use peaked at 35,295 MiB during
Sandstone and 33,985 MiB during llama.cpp, including the idle API.
Sandstone reported readiness after 14 and 43 seconds. Build work overlapped
parts of the llama.cpp runs and file residency was uncontrolled. The
warm comparison cannot establish a startup advantage. With just two
processes per engine, the percentages describe these prompts and this run.

## Does quantization explain the gain?

The 16.5% lead compares two configurations. The [Qwen adapter](turing-engine.md)
cannot run the installed Q4_K_M matrices unchanged. The 510 BF16 rows
check whether the Sandstone update changed its scores. They say nothing
about llama.cpp quality or the cost of its weight format.

To check the effect of the engine update, we reran the previous
[text executable](turing-prompt-half.md) on the same RTX 8000, with
the same read-only NVFP4 file, client executable, prompt IDs, draft
limit and request order as the new Sandstone runs. This extra control
used one fresh process after the comparison. The idle service had since
been updated. The existing two new processes supply the current column.
The last row divides timed tokens by total decode time for each build.

| Tokens/s | Previous Sandstone | Current Sandstone | Same-weight gain |
| --- | ---: | ---: | ---: |
| Structured | 54.94 | 72.31 | +31.6% |
| Conversation | 41.69 | 50.55 | +21.3% |
| Prose | 41.57 | 48.82 | +17.5% |
| Longer prompt | 42.05 | 50.12 | +19.2% |
| Combined | 44.42 | 54.01 | +21.6% |

All 2,048 output IDs matched. Each structured request took 66 verification
windows and accepted 192 of 194 offered drafts on both builds. Mean decode
time fell from 4.642 to 3.527 seconds with that work held fixed. The other
three workloads used fewer windows on the current build, so adaptive
drafting contributed. The separate [Q8 test](../precision/turing-q8-verification.md)
bracketed the layout change with two baseline runs and also found a
structured gain of 30.7% at fixed window count.

The previous build trailed llama.cpp by 4.2% on this mix despite using
the same NVFP4 pack as the current build. Changing weight precision
cannot explain the Sandstone improvement. The contribution of weight
format to the remaining cross-engine gap is unknown.

- Previous executable SHA-256 `d7fc98d0d305fc9f57486c838799c49e28e63c4f7c9370b8e798e88c76406335`
- Private control archive SHA-256 `c6a70661a99b2e8f73c8b57bfbf8203b8ca8bb0fd56b9e9ec92daeea1ae364ee`

## Identical weights across engines

On 2026-12-12 we ran a shorter test with both engines reading the same
GGUF on the RTX 8000. **llama.cpp led on both prompts.** All 256
measured output IDs matched across the two engines. We also ran the
deployed Sandstone binary with its native NVFP4 pack as a separate control.

| Warm decode, tokens/s | llama.cpp, shared GGUF | Experimental Sandstone, shared GGUF | Sandstone, native NVFP4 |
| --- | ---: | ---: | ---: |
| Structured, 99 input tokens | 64.97 | 55.73 | 69.75 |
| Conversation, 39 input tokens | 40.19 | 37.07 | 51.20 |
| Combined | 49.66 | 44.51 | 59.01 |

Relative to llama.cpp, Sandstone went from 10.4% behind on shared
weights to 18.8% ahead on its native pack. That switch changes weight
representation, GPU kernels and the generated text. The native sequences
first diverged at token 2 on both structured requests and token 22 on
both conversations. We cannot assign a percentage to quantization alone.
The earlier 16.5% lead describes the two deployed formats on a longer
four-workload mix. It does not establish a general engine advantage.

### Shared file and experimental build

We started with the [installed Q4_K_M GGUF](turing-comparison.md#configuration-and-provenance).
Sandstone requires BF16 token embeddings and GDN alpha and beta matrices.
We dequantized those 97 Q4_K tensors to FP32 and rounded to BF16 once,
using round-to-nearest-even. We verified the other 769 payloads byte for
byte against the original. Both engines mounted the resulting file
read-only. Its 866 tensors comprised 360 F32, 342 Q4_K, 67 Q6_K and
97 BF16 tensors. Sandstone reported loading the full 18,661,269,504
payload bytes. The temporary file occupied 18,672,264,800 bytes in RAM.

The private test build used the same runtime sources as above with two
changes to the Qwen adapter. It admitted Q4_K and Q6_K linear weights
through the existing [MMQ kernels](turing-mmq.md) and mapped GGUF tensor
offsets into the native loader. It split the 65 blocks into 64 main
layers and one MTP layer, mapping the last block's NextN projection and
norm names to their MTP equivalents. The native pack supplied the outer
startup metadata. All layer weights, the head, embeddings, MTP weights
and geometry came from the shared file. This adapter was never deployed.
Standard builds still require a native pack.

### Timing and limitations

One process per column ran in table order, with the settings above and
the idle text API resident. Each process served one excluded structured
warm-up, two structured requests and two conversations. We verified the
input IDs, zero prompt reuse, MTP activity and 64 outputs per request.
The two workload rows average request rates. The combined row divides
252 timed tokens by total decode time. Startup and first-token time are
excluded. The build finished during llama.cpp startup, before timed
requests. Peak sampled temperature was 42.12 °C with no sampled software
thermal slowdown.

| Decode time in ms, request order | llama.cpp, shared | Sandstone, shared | Sandstone, native |
| --- | ---: | ---: | ---: |
| Structured 1 | 970.849 | 1,130.6 | 930.0 |
| Structured 2 | 968.657 | 1,130.2 | 878.0 |
| Conversation 1 | 1,568.398 | 1,666.7 | 1,205.0 |
| Conversation 2 | 1,566.657 | 1,733.6 | 1,257.2 |

On each structured request both shared-file runs accepted 47 of 47
drafts. The timing gap persisted even with identical continuations and
acceptance. On conversation, Sandstone accepted 40/71 and 39/74 versus
37/75 twice for llama.cpp. Identical weights do not force the same draft
policy or arithmetic. This single pass cannot establish the size of the
gap across other prompts or isolate the cost of each kernel.

- Shared GGUF SHA-256 `26db8396c4ddcf8c3738f73178cee5df7af1f7c7d37cb73207a46b9b9e1cd53d`
- Experimental binary SHA-256 `a55200eb7ecc3d2afee6a6e6370c1d0948065f5c411060111b45f452115cab97`
- Private archive SHA-256 `8262284775196e433d55cdb09be878e5fbee103f45530372c6b8b29cc35b4e9f`

The archive retains the adapter diff, file builder, benchmark client,
inputs, token IDs, responses, timings and GPU samples. The temporary
weights, executables and containers were removed.

## Evidence

- Sandstone executable SHA-256 `d4205dd4be692f835da338a2f7d293099214a00df55f5bb24b1c484a0969f494`
- llama.cpp image SHA-256 `612cb22b23690341a28551b1c3d3401e7dd27d30cc66ec02b002e1a75c002081`
- Private archive SHA-256 `ac564f22685ae53b8c837501086b156b800989875312b76e045d62be79c70512`

The archive holds the request IDs, drivers, replies, GPU samples, build
logs and BF16 comparison rows. The next check for the agent is a short
shared-file test with drafting disabled to separate plain decode from
MTP overhead. Leave the 256K and full document reruns for a change that
affects those workloads.

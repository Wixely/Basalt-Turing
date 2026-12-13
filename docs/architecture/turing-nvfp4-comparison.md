# Qwen3.8-27B with the same NVFP4 weights

Measured 2026-12-12. Review 2026-12-19. Owner agent.

The [2026-12-13 comparison](turing-nvfp4-code-json.md) repeats these
MTP requests on the updated engine and adds code and mixed JSON prompts.

## Warm decode on the RTX 8000

With MTP, Sandstone decoded **52.3% more tokens/s** than llama.cpp with the same
QUASAR weights on these two short workloads. The eight timed requests
per engine took 8.542 s in Sandstone and 13.009 s in llama.cpp after
the first token. This measures warm decode and excludes loading and
prompt processing.

| Tokens/s in process order | llama.cpp A1 | Sandstone B1 | Sandstone B2 | llama.cpp A2 |
| --- | ---: | ---: | ---: | ---: |
| Structured, 99 input tokens | 47.74 | 69.70 | 69.78 | 47.48 |
| Conversation, 39 input tokens | 32.76 | 51.19 | 51.18 | 32.59 |
| Combined | 38.85 | 58.99 | 59.01 | 38.64 |

Each engine repeated its own output on all four prompts. Across engines
both structured answers and the second conversation matched for all 64
tokens. The first conversation diverged at token 22 in both runs.
Restricting the comparison to the three matching continuations gives
61.65 versus 41.17 tokens/s. Equal stored weights still allow different
activation precision, rounding and drafting decisions. This test does
not measure accuracy or establish the cause of the one disagreement.

### Method

We used the [three-draft settings](turing-q8-comparison.md#what-we-compared)
on the same Linux Quadro RTX 8000 at 250 W. The text API stayed idle
and resident. The vision model was unloaded. The peak sampled temperature
for the NVFP4 runs was 44.25 °C with no sampled software thermal slowdown.
The two Sandstone processes used the deployed binary with the benchmark
setting `--spec 4`. No adapter patch was needed for this comparison.

Each fresh process served a structured warm-up, then two structured and
two conversation requests. We verified identical input IDs, zero prompt
reuse, active MTP and 64 generated tokens per request. Each workload row
averages rates of 63 tokens divided by engine decode seconds. Combined
rates divide all timed tokens by total decode time. Sandstone reported
`BDONE` over native IPC and llama.cpp reported `predicted_ms` over
loopback HTTP. The first llama.cpp warm-up included about 39 seconds
of prompt time and 10 seconds of decode. The second process reused the
CUDA compilation cache. Neither warm-up counts toward the result.

### How much did MTP help?

Sandstone led by **13.7% without drafting**. MTP more than doubled its
throughput on this mix, compared with a 51.6% increase for llama.cpp.
The larger gain from drafting accounts for most of the 52.3% lead with
MTP enabled. These are whole-engine measurements. They include the cost
of making drafts and the benefit of accepting them.

| Warm tokens/s | Sandstone off | llama.cpp off | Sandstone on | llama.cpp on |
| --- | ---: | ---: | ---: | ---: |
| Structured | 29.03 | 25.55 | 69.74 | 47.61 |
| Conversation | 29.06 | 25.56 | 51.19 | 32.67 |
| Combined | 29.05 | 25.55 | 59.00 | 38.74 |
| Increase with MTP | | | +103.1% | +51.6% |

We repeated the same four requests in two fresh processes per engine,
using Sandstone `--spec 1` and llama.cpp `--spec-type none`. The rebuilt
GGUF matched the previous SHA-256. We verified the same engine binaries,
client and prompt IDs. Sandstone reported 63 single-token steps and no
drafts on every timed request. llama.cpp skipped all 15 draft-layer
tensors and reported speculation disabled. Neither engine reused prompt
tokens. The MTP-on and MTP-off runs were separate ABBA sequences.

| MTP off, tokens/s in process order | llama.cpp A1 | Sandstone B1 | Sandstone B2 | llama.cpp A2 |
| --- | ---: | ---: | ---: | ---: |
| Structured | 25.56 | 29.05 | 29.01 | 25.54 |
| Conversation | 25.55 | 29.07 | 29.05 | 25.56 |
| Combined | 25.56 | 29.06 | 29.03 | 25.55 |

Without MTP, 504 timed tokens took 17.351 s in Sandstone and 19.723 s
in llama.cpp. Sandstone took 22 and 54 seconds to become ready. This
spread is outside the decode timings. Peak sampled temperature was
46.78 °C with no sampled software thermal slowdown.

Both structured continuations matched across engines and modes. On
those identical outputs Sandstone led by 13.6% without MTP and 46.5%
with it. Each engine repeated its own answers within each mode.
Sandstone also kept all four outputs unchanged when drafting switched
off. Both llama.cpp conversations changed at token 22. With drafting
off, the two engines first differed at tokens 27 and 22 respectively.
This sample cannot establish which answers were more accurate.

### What changes with Q4_K_M?

We also tested the original Q4_K_M GGUF on llama.cpp with the same four
requests and settings. This was one fresh process after the paired runs.
The initial Q4_K_M attempt had timed out during startup while the repacker
was reading weights. It served no timed requests. We released the RAM file
before retrying. The Q4_K_M column is a single-pass reference.

| Warm tokens/s | llama.cpp Q4_K_M | llama.cpp QUASAR | Sandstone QUASAR |
| --- | ---: | ---: | ---: |
| Structured | 64.88 | 47.61 | 69.74 |
| Conversation | 40.10 | 32.67 | 51.19 |
| Combined | 49.56 | 38.74 | 59.00 |

Q4_K_M gave llama.cpp 27.9% higher throughput than QUASAR here.
Sandstone's native configuration led that faster llama.cpp baseline
by 19.0%. The [earlier shared GGUF experiment](turing-q8-comparison.md#identical-weights-across-engines)
favored llama.cpp on Q4_K and Q6_K projections. Together these results
show that the ranking depends on the weight format and execution path.
The QUASAR comparison holds stored weights fixed. It cannot isolate
individual kernels or establish a speedup for vision or long contexts.

## Weight check

The input was the [QUASAR pack](turing-model.md#model-and-command).
The temporary GGUF used the installed Q4_K_M file's tokenizer and Qwen
metadata, with the context length set to 262,144 and the file type set
to NVFP4. We checked the shapes of all 866 non-scale tensors against
the GGUF template. All weights came from the Basalt pack. The file
contains the 64 main layers and one MTP layer. It omits DFlash and vision.

| Tensor group | Count | Conversion |
| --- | ---: | --- |
| NVFP4 projections | 400 | Reordered the packed codes and tiled scales into GGML type 40 |
| F32 | 761 | Copied bytes, including 400 tensor scales and the output scale vector |
| BF16 | 97 | Copied embeddings and GDN alpha and beta matrices |
| Q8_0 | 8 | Copied MTP projections |
| FP8 | 1 | Copied the E4M3 output head, changing the type ID from 44 to 43 |

For each group of 64 NVFP4 values we wrote four scale bytes followed by
32 code bytes. Within each 16-value group the low and high nibbles pair
positions eight apart. The reader reversed this mapping and checked
all 24,326,963,200 codes and their 1,520,435,200 block scales against
the source planes. The other 867 tensor payloads matched byte for byte.
The final file included 28 bytes of trailing alignment padding.

The MTP layer maps to block 64. Its input projection, embedding norm,
hidden norm and output norm use the NextN names `eh_proj`, `enorm`,
`hnorm` and `shared_head_norm`. The output head retains one FP32 scale
per vocabulary row. The conversion does not quantize a second time.

## Evidence and follow-up

- Native pack SHA-256 `5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba`
- NVFP4 GGUF SHA-256 `8afc0ac1d81cc1a6c6f54c645a24c41367850071f310b6179e965e9de7c09061`
- Q4_K_M SHA-256 `e11441c6ceb9c824e86ac14bd6bdf47a67342da598e7a725e12a7fc6c3223311`
- Sandstone executable SHA-256 `d4205dd4be692f835da338a2f7d293099214a00df55f5bb24b1c484a0969f494`
- llama.cpp build 12977, commit `1579b0254`, image SHA-256 `612cb22b23690341a28551b1c3d3401e7dd27d30cc66ec02b002e1a75c002081`
- MTP-on archive SHA-256 `0ae9584952ebdfd785c8b5764f2244442f6a2212256a028dfeb61ad58230737a`
- MTP-off archive SHA-256 `7aceada707eaa8035b1362ffdae475b61af2abb591ead13a4a483dbe74743098`

The private archives contain the repacker source, build commands, verification
log, benchmark client, prompts, output IDs, timings and GPU samples.
The 18,019,222,112-byte GGUF was temporary. The
[decode profile](turing-decode-stages.md) separates draft generation from
verification and shows when a third draft paid off.

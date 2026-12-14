# Turing prompt FFN at 256K

Measured 2026-12-10. Review 2026-12-17. Owner: agent.

The deployed [prompt FFN runtime](turing-prompt-half.md) completes this
256K request in 670.84 seconds, averaging 11.34% less time than the previous
six-warp runtime and 43.62% less than the installed llama.cpp MTP configuration.
All six runs and API restoration passed. The full sequence took about
90 minutes; routine optimization will use the shorter checks described below.

## Method and provenance

One RTX 8000, 250 W limit, unlocked clocks, Linux, FP16 K/V, context
262144, one running request and no prompt reuse. Dense matrices reside
on the GPU. Sandstone keeps embeddings on the host; there are no expert
tiers or vision. The owned API is absent during the benchmark and its
saved configuration is restored afterward. Other services are left alone.
No model or image is downloaded.

Six fresh processes run in nested ABBA order:

1. Previous Sandstone, A1.
2. Current Sandstone, B1 for the runtime comparison and A1 for llama.cpp.
3. llama.cpp, B1.
4. llama.cpp, B2.
5. Current Sandstone, B2 for the runtime comparison and A2 for llama.cpp.
6. Previous Sandstone, A2.

The runtime comparison uses runs 1/2/5/6 in A/B/B/A order; the two llama.cpp
measurements occur between its candidate repeats. The configuration
comparison uses consecutive runs 2/3/4/5. This shares the current-runtime
measurements and brackets both comparisons in the same session. Two
observations per configuration show pair spread, not a population error bar.
Filesystem caches are retained, with no request warm-up. Model checksum
verification occurs before the first process starts.

The previous runtime source is `596f8ed77`; the current source is
`575f2b540`. Frozen executable SHA-256 values:

- Previous: `56e0c2a51dff4dd6dfd7a64fa2e2739a07866a625304f59b061601f55440bd58`.
- Current: `d7fc98d0d305fc9f57486c838799c49e28e63c4f7c9370b8e798e88c76406335`.
- Stage client: `a46788d03a3a8561e98b2350724acfbb870672e8f72f98117f2c4d9fc96fab94`.

Sandstone uses CUDA 13.0.88 and GCC 13.3.0. Both revisions use the same
native Qwen3.8-27B NVFP4 pack, SHA-256
`5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba`.
Arguments shared by both:

```text
--spec 3 --max-context 262144 --kv fp16 --max-running 1 --prompt-cache 0
```

The adaptive MTP policy may choose fewer than three verification rows;
three includes the anchor, allowing at most two drafts. Reproducible-policy
mode is off, matching the deployed policy. Decode windows, accepted and
offered drafts are retained so throughput can be assessed with policy cost.

llama.cpp is build 12977, commit `1579b0254`, GCC 14.2.0, using the existing
Q4_K_M GGUF and embedded MTP tensors. GGUF SHA-256:
`e11441c6ceb9c824e86ac14bd6bdf47a67342da598e7a725e12a7fc6c3223311`.
Its arguments are:

```text
--ctx-size 262144 --parallel 1 --gpu-layers 99 --flash-attn on
--cache-type-k f16 --cache-type-v f16 --threads 8 --no-context-shift
--no-webui --spec-type draft-mtp --spec-draft-n-max 3 --metrics
```

This permits three draft tokens and four-token verification. The engines
retain their respective MTP policies and batch defaults: Sandstone prompt
chunks are 4096 rows, llama.cpp logical/physical batches are 2048/512.
The GGUF and native pack differ in quantization. This compares the specified
installed configurations and does not establish equal model quality or
the fastest attainable llama.cpp settings.

Each request supplies the same 261880 pretokenized input IDs and asks
for 256 output tokens, temperature zero, seed 42, normal EOS. Input SHA-256:
`ce1b87138526dbe2509976da1cf80130c519c6aa3c7255fbb4d33d140c7c0f44`.
The llama.cpp JSON request has SHA-256
`4dbab685a674cd88575e9fd9c8fc103843d64f9caa04275a402adeb6921d65c5`.
Tokenization and fixture construction are outside request timing.

Startup includes container launch through readiness, polled every 200 ms.
Request timing starts afterward. Time to first token and total request
are client spans: native IPC versus streamed HTTP on loopback. Native
internal prefix timing excludes the final prompt token and first selection;
it is retained separately. The HTTP stream includes returned token IDs.

## Stage timings

Seconds, measured by the client. Startup is separate from request time.
The decode span covers the remaining 255 tokens after the first token.

| Run | Configuration | Launch to ready | First token | Remaining 255 | Complete request |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Previous Sandstone | 16.546 | 743.495 | 12.893 | 756.388 |
| 2 | Current Sandstone | 15.745 | 657.845 | 12.980 | 670.825 |
| 3 | llama.cpp MTP | 32.158 | 1170.475 | 19.433 | 1189.908 |
| 4 | llama.cpp MTP | 32.140 | 1170.772 | 19.057 | 1189.829 |
| 5 | Current Sandstone | 16.145 | 657.880 | 12.977 | 670.858 |
| 6 | Previous Sandstone | 16.959 | 743.906 | 12.941 | 756.847 |

| Mean stage | Previous Sandstone | Current Sandstone | llama.cpp MTP |
| --- | ---: | ---: | ---: |
| Launch to ready | 16.753 | 15.945 | 32.149 |
| First token | 743.701 | 657.863 | 1170.624 |
| Remaining 255 tokens | 12.917 | 12.979 | 19.245 |
| Complete request | 756.618 | 670.841 | 1189.869 |

The native internal prefix mean falls from 743.566 to 657.728 seconds,
11.54% less time. Current Sandstone uses 0.061 seconds more for the remaining
tokens (0.48%). Previous runs use 116/117 decode windows and accept 139/138
of 177 offered drafts; current runs use 118/118 windows and accept 137/137
of 177. Outputs and adaptive decisions differ between revisions, so this
does not isolate decode kernel performance. llama.cpp accepts 162 of 278
drafts in both runs; its verification-window count is not directly reported.

Current Sandstone takes 43.80% less time to first token and 32.56% less
time for the remaining tokens than this llama.cpp configuration.
Complete-request pair spreads, defined as range divided by mean, are
0.061%, 0.0049% and 0.0066% for previous, current and llama.cpp respectively.
llama.cpp's remaining-token span varies by 1.95%; the cause is unisolated.
These are two observations per configuration on one fixture.

## Validation and evidence

All runs return 256 tokens and finish at the requested length. All 261880
input IDs match between the native and HTTP fixtures. Each configuration
repeats its output exactly. Output token-file SHA-256 values:

- Previous: `e285d42931468131bc0d3af3bb2dd47c97d9740274284e7f080d24c6036241d6`.
- Current: `35f969caed52dd8e4d6b2451c29bca4b4efee34192b8d17b30ff89bad6b7666c`.
- llama.cpp: `d37a67f4646e15bd012b340ccbdf1b4b4b0c39ab3caf730a8c2238f73621ada7`.

Current output also matches its prior non-MTP run. It differs from the
previous runtime after 103 matching IDs; 151 aligned IDs differ. The
[precision assessment](../precision/turing-prompt-half.md) records the
available BF16 check and numerical outliers. This timing experiment adds
no new BF16 reference or semantic quality evaluation.

Telemetry contains 2637 samples. Peak temperature is 58.91 C and peak
GPU memory is 34883 MiB; no software or hardware thermal slowdown is
reported. The power limit stays at 250 W. Busy samples span 1440 to
1620 MHz, including initialization. Other service states are unchanged.

The restored API's raw, streaming and chat responses match the prior
qualified content, usage and finish reasons. Streaming terminates normally.
Container configuration, profile and actual executable checks pass. No
benchmark containers remain and no model or image was downloaded.

Private evidence retains commands, client source, fixtures, raw protocols,
stage counters, metrics, output IDs, telemetry and validation receipts.
The archive excludes model payloads, executable copies and private service
settings. Archive SHA-256:
`3130957aad3ee113796de31e447b1faf7bfac44bcc3be4b7cf488a6e9a48c154`.
The off-machine copy and all 87 manifest entries verify.

## Test cadence and remaining work

Owner agent: use targeted kernel checks and short 2K/8K benchmarks during
optimization. Use 32K/64K checks when the change depends on context length.
Reserve full 256K comparisons for selected milestones or changes affecting
long-context correctness. Batch promising changes before another full run.
Reuse the recorded llama.cpp baseline for internal estimates, explicitly
labeling it historical; refresh it for a fresh comparative performance claim.
Repeat or broaden checks when failures, new changes or unresolved risks
justify the cost. Required correctness checks still apply to affected paths.

The [attention scheduling screens](turing-attention-scheduling.md) reject
larger blocks and a QK loop reorder without full-engine runs. Owner agent:
next inspect register lifetimes and cache addressing with targeted checks
and short benchmarks.
Owner TBD: matching chat-reference and semantic long-context qualification,
Windows runtime, concurrency and other model packs.

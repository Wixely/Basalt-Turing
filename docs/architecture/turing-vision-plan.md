# Faster vision execution plan

Created 2026-12-11. Review 2026-12-18. Owner: agent.
Status: [lazy loopback vision](turing-vision-opt-in.md) now uses the [475-row cutoff](../precision/turing-vision-475.md). The [image-budget record](../precision/turing-vision-image-budget.md) supports
512-token images and a 1024-token document option. [Prompt FFN scale fusion](../precision/turing-vision-fused-swiglu.md) saved 15 to 18 ms
on two images; a [three-image llama.cpp check](turing-vision-textvqa10.md#fused-prompt-build-against-installed-llamacpp) shows a lead with one fewer correct answer.
The [FP16/BF16 check](../precision/turing-vision-fusion-quality.md) retained both scores and cut paired wall time 13.8%; fused 1024-token documents scored 9/10. The [final MMStar rerun](../precision/turing-vision-final-mmstar.md) retained all 30 earlier answers.

## Objective and measured starting point

Reduce image-request latency on RTX 8000, beginning with Qwen3.8-27B.
Measure time to first token, complete-response time and retained VRAM.
Keep shared serving code model-agnostic and preserve the Blackwell path.
Qualify other model adapters separately before claiming broader support.

The [MMStar sample](turing-mmstar30.md) establishes the current baseline:

| Measurement | Dynamic encoder | Resident encoder |
| --- | ---: | ---: |
| Correct answers | 20/30 | 20/30 |
| Mean encoding time, all 30 | 244.525 ms | 95.734 ms |
| Mean response time, common last 29 | 835.447 ms | 684.632 ms |

All 30 native answers are identical between these paths. A single-image
alternating check measures 14.67% less complete-request time with residency.
The resident process retains about 1.25 GiB of VRAM at the tested cap.
Installed llama.cpp scores 20/30 and averages 699.070 ms on the same last
29 questions. Those consecutive runs do not establish a stable speed lead;
the native NVFP4 and llama.cpp Q4_K_M weights also differ in precision.

Thirty questions cannot establish quality equivalence. Both configurations
score 0/5 on the sample's science questions. High-resolution OCR remains
unqualified. All reported measurements use a 250 W GPU power limit.

## Intended architecture

Use the existing resident GPU encoder and external-image protocol first.
The encoder owns its weights and reusable workspace for the service lifetime;
the text engine consumes projected rows through the existing serving loop.
Reserve encoder memory before sizing text-engine memory. Keep image geometry
and preprocessing in the existing model interfaces and native encoder.

`src/dense/session.cpp::images_done` currently detaches the dynamic encoder.
`src/dense/model.cpp::vision_attach` then allocates and uploads it again.
The resident sidecar already avoids this work. Reuse that implementation.

`serve/engine/vision.py::Vision` starts the sidecar without forwarding a
maximum image-token argument. Trace the existing configuration contract and
make the intended cap consistent across preprocessing, startup allocation,
request validation and cache identity. The tested 1024-token cap must not
silently become a quality default for larger images.

Consider in-process residency or a different embedding transport only if
profiling shows that sidecar overhead warrants the additional complexity.
Keep one winning implementation per supported backend, without public
kernel-tuning switches.

## Work sequence

All stages are owned by the agent. Each accepted implementation gets a
separate logical commit with its evidence and limitations.

| Stage | Work | Completion criterion |
| --- | --- | --- |
| 1. Integrate the measured gain | Prepare a resident vision API candidate; trace image limits, startup ordering, child lifetime and memory allocation. | Real API requests use GPU residency and the intended cap; restart, cancellation and repeated requests release resources correctly. |
| 2. Attribute remaining time | Add or reuse optional native timing for the stages below; collect a short resolution sweep. | Stage totals reconcile with wall time, and the largest avoidable cost is identified. |
| 3. Optimize the measured bottleneck | Screen one change at a time against the resident baseline. | A short alternating comparison confirms an end-to-end gain exceeding observed run spread, with required parity and no decode regression. |
| 4. Evaluate quality tradeoffs | Measure smaller image budgets and, only if justified by profiles, changed arithmetic. | Report latency, memory and per-case accuracy together; retain quality-reducing modes as explicit opt-ins. |
| 5. Qualify and deliver | Run the milestone checks, document operating limits and prepare rollback. | A reproducible candidate passes the API and quality checks; deployment uses the verified configuration. |

Stage 1 starts with FP16 K/V, drafting disabled and one running request.
Test a small image, a dense-text image, multiple images and an over-limit
request. Account for all image tokens plus text and output space when
choosing context: a 4096-image-token case cannot fit a 4096-token context.
Record maximum supported image size and peak memory rather than inferring
them from the small-image result.

## Profiling and candidate selection

Measure CPU wall time and GPU event time separately. Instrumentation is
off by default and must not synchronize every kernel in performance runs.
Separate process/model startup, first request and subsequent requests.

| Stage to time | First investigation if it dominates |
| --- | --- |
| Image decode, resize and patch construction | Repeated preprocessing, allocation and host copies |
| Encoder allocation and weight upload | Verify that residency removes repeated work |
| Patch embedding and transformer GEMMs | Actual cuBLAS kernel selection, achieved throughput and conversion cost |
| Attention, norms and activation operations | Memory traffic, launch overhead and shape-dependent behavior |
| Projector and embedding transfer | GPU-to-host copy, file/protocol handling and text-engine upload |
| Multimodal prompt prefill | Image-token cost and existing prompt-kernel behavior |
| First decode step and remaining decode | Text-generation cost, measured separately from encoding |

Start with roughly 256, 1024 and 4096 image-token workloads where memory
and context permit; record actual dimensions and token counts. Include a
photograph, OCR/document image and chart. Use the same input bytes for
engine comparisons and distinguish cold cache from repeated-image reuse.

Potential experiments remain conditional on that profile: reuse scratch
buffers, remove redundant copies, fuse adjacent operations, or capture
repeated launches for supported shapes. The current CUDA encoder calls
cuBLAS with BF16 matrix inputs and FP32 accumulation. NVIDIA's
[compute-capability table](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/compute-capabilities.html#tensor-core-operations)
lists FP16, but not BF16, Tensor Core input on sm_75. A Turing-only FP16
encoder experiment is therefore justified; the measured gain and numeric
error, not the precision label, decide whether to retain it. Preserve the
Blackwell BF16 path and leave shared serving behavior unchanged.

Prioritize by measured share of request time and implementation cost.
At the observed resident mean, eliminating all 96 ms of encoding could
save only about 14% of a 690 ms request. Prefill or decode may therefore
offer more benefit than further encoder work for short-answer requests.
Long descriptions need a separate decode measurement. Image-plus-MTP
requires its own correctness work and remains outside the first change.

## Short validation loop

- During development, use three fixed images and a short text regression.
  Run kernel microbenchmarks only for the operation being changed.
- For a promising candidate, run fresh-process A/B/B/A checks in one session
  with frozen fixtures, placement, power limit and decoding settings.
  Report cold startup separately; report all four measurements and spread.
- Repeat a noisy comparison only when the result could change the decision.
  Record clocks, temperature and concurrent GPU use to explain outliers.
- At an integration milestone, rerun the frozen MMStar 30 and add a fixed
  ten-image high-resolution OCR/document slice, selected before execution.
  Use published answers where available and a declared exact-match or
  task-appropriate scoring rule. Keep IDs and per-case regressions.
- For neutral changes, require identical embeddings where applicable and
  identical greedy answers. Kernel changes also require CPU-reference and
  baseline parity at real model shapes and boundary cases.
- For changed numerics, use the repository's paired quality suite and
  precision documentation requirements as well as image-specific accuracy.
  A short smoke result does not qualify a new precision default.
- Compare the final candidate with installed llama.cpp on matched image
  bytes, prompt tokens, cache conditions and output rules. Report answer
  length and accuracy beside speed. Investigate its slow first request
  separately rather than including it in a steady-state speed claim.

No routine 256K runs. Use larger context tests only when a change affects
context-dependent memory or execution. Check Windows builds and lifecycle
behavior before claiming Windows runtime support; report unavailable
hardware validation explicitly.

## Delivery and resource limits

Keep the current text API and unrelated services intact while validating
the candidate. Reuse installed models and cached container images. Use
temporary containers with automatic removal, bound fixture/cache storage,
and remove private binaries and payloads after verifying compact evidence.
Record revision, binary and model hashes, commands and raw measurements.

Before enabling the vision service, verify restart and shutdown, temporary
file cleanup, memory after repeated requests, and rollback to the existing
text service configuration. Concurrency, video, quantized vision K/V and
additional model adapters each need separate qualification.

## Stage 1 candidate check

On 2026-12-11, a separate loopback API candidate on the RTX 8000 used the
existing GPU sidecar with an explicit 1024-token image cap. The server
started the encoder with `--gpu --max-tokens 1024` before loading the text
engine. It used the existing Qwen3.8-27B pack, FP16 K/V, 4096 context and
one request slot. Drafting was inactive. The GPU power limit was 250 W.

| Request | Observation |
| --- | --- |
| Controlled small image | HTTP 200; heading and shapes identified; output reached the 64-token cap before the number |
| Synthetic text receipt, 1600 x 1200 | HTTP 200; total `47.95` and reference `BLUE-4821` read correctly; 997 prompt tokens |
| Two controlled images | HTTP 200; answer `6` colored shapes; 414 prompt tokens |
| Five receipt images | HTTP 400; 4887 prompt tokens plus 16 output tokens exceeded context 4096 |

A client timeout at 100 ms was followed by an identical successful receipt
answer. The candidate then stopped and restarted cleanly; another receipt
request succeeded. The resident encoder used 1282 MiB of GPU memory before
and after the repeat. Its test container removed itself on shutdown, and
the original text API stayed healthy with images disabled. These checks
cover one model, one card and one request slot. The receipt is synthetic,
so it cannot stand in for the planned OCR accuracy slice.

## First cost attribution and image-budget screen

The retained 30-question resident run has a complete `DONE` line for each
answer. Mean times in milliseconds, including the first question, are:

| Stage | Time | Share of 689.556 ms complete request |
| --- | ---: | ---: |
| Image encoding | 95.734 | 13.9% |
| Multimodal prompt read | 519.337 | 75.3% |
| Two-token generation | 69.503 | 10.1% |
| Client and protocol remainder | 4.982 | 0.7% |

The 30 image counts range from 66 to 722 tokens. Prompt-read time tracks
total prompt tokens closely in this sample (correlation 0.997). The largest
case has 860 prompt tokens and takes 1483.8 ms to read. These numbers come
from the native client and engine protocol; they exclude API preprocessing
and do not resolve individual GPU kernels. They point to visual-token count
as the first variable to test.

One synthetic 1600 x 1200 receipt was read at three encoder budgets. The
prompt, decoding settings, pack and card were the same; each reported zero
reused prompt tokens. Results are one-run screens from separate service
starts, not an alternating performance comparison.

| Image cap | Prompt tokens | Wall time | Requested result |
| ---: | ---: | ---: | --- |
| 256 | 259 | 2.13 s | Correct total and reference |
| 512 | 519 | 2.09 s | Correct total and reference |
| 1024 | 997 | 3.40 s | Correct total and reference |

A second synthetic image uses 20-pixel text and asks for its final code.
With no prompt reuse, 256 tokens produced unrelated text at the 24-token
output cap. The 512- and 1024-token runs both returned `L9X2-573Q` in ten
output tokens. Their prompt sizes were 520 and 998 tokens and wall times
were 1.98 and 3.00 seconds. The 512-token result is promising; the 256-token
failure shows a real detail tradeoff. Neither image establishes a safe
default for photographs, documents or diagrams. One 512-token repeat hit
the prompt cache and took 1.20 seconds; it is excluded from uncached
comparisons.

Private evidence contains the three candidate configurations, exact API
requests and responses, synthetic image sources, source snapshots and the
measurement record. Archive SHA-256:
`f5d78851972f6d67bc1a3fe7553eaf1e96ba831497ab5aeb0848a66dda2e6eaa`.
The off-machine copy and all 30 manifest entries verify. Temporary test
containers are gone; the live text API is unchanged.

## Published scene-text check

Ten distinct images and questions were frozen from
[TextVQA validation](https://huggingface.co/datasets/mm-eval/TextVQA) at
revision `947a10be5447e8f158b61ba3b3015e0567096562` before either
budget ran. The deterministic filter and row IDs are in the private evidence.
All images have a side of at least 1024 pixels. This is a scene-text slice;
document OCR at larger sizes still needs its own check.

Each question adds the same short-answer instruction. Both budgets use the
same installed pack, 4096 context, FP16 K/V, drafting off, one request slot,
temperature zero, seed 42 and a 32-token output cap. The RTX 8000 power
limit is 250 W. Ten requests run in dataset order in each fresh process;
the budget order is 512 / 1024 / 1024 / 512. Startup time is excluded.

All 40 answers match after trimming whitespace. Eight of ten distinct
answers match at least one of the ten published annotations. A simple
case-insensitive consensus score, `min(1, exact annotator matches / 3)`,
totals 7.33/10 at either budget. This is a small diagnostic score, not
the official TextVQA metric. Both budgets miss the clock-time and red-label
bottle questions. HTTP usage reports zero cached tokens; engine-level prompt
reuse was not independently captured.

| Mean wall time for ten questions | 512 tokens | 1024 tokens |
| --- | ---: | ---: |
| First process pair | 1.396890 s | 1.819772 s |
| Second process pair | 1.397215 s | 1.821256 s |
| Mean of both | 1.397052 s | 1.820514 s |

The 512-token cap takes 23.26% less wall time on this fixed slice. Both
process pairs agree closely. Prompt sizes fall from 606–865 tokens at the
1024 cap to 510–534 tokens at the 512 cap. This supports an optional
scene-text speed setting on this card; the 256-token fine-print failure and
missing document coverage argue against changing the default yet.

The private archive contains source and configuration snapshots, the
selection manifest, all ten images and their hashes, requests, all 40
responses, timing order and the score calculation inputs. Archive SHA-256:
`58d648a9def4a6d2b10bd235aed21c27b00ed45f5c8b40490acef41d538dc9ff`.
The off-machine copy and all 100 manifest entries verify. The temporary
containers and duplicate remote image copies are removed.

The [installed llama.cpp check](turing-vision-textvqa10.md) finds one more
correct answer and a 125 ms lower warm mean at the same 512-token cap.

## Native API stage probe

A short-lived diagnostic copy of the 512-token API served the synthetic
fine-print image once without prompt reuse. It returned the requested code
in 1.969 s. Its service timer measured 315 ms for media handling, including
314 ms in the resident encoder call. The native engine log measured 975 ms
to read 520 prompt tokens and 351 ms to generate ten tokens. The remaining
328 ms is the difference between HTTP wall time and those timers; it includes
unmeasured API, engine handoff and scheduling work, so it is not assigned to
one component. The timers cover different process boundaries and are
rounded; this is a cost screen, not an end-to-end kernel profile.

In a separate resident sidecar run, the same fine-print image took 256,
257 and 260 ms internally at 512 tokens (494 image tokens). At 1024 tokens
(972 image tokens), the sidecar reported 525, 529 and 523 ms. These are
encoder-reported times after process startup; they do not include the API
request. They make prompt reading the largest measured stage at 512 tokens,
while image encoding remains substantial. The diagnostic source and logs
are retained privately under `build/vision-api-probe` on the test host. The
temporary container was removed; the original text API remains running.

The [FP16 encoder experiment](../precision/turing-vision-fp16.md) cuts
three-image API time by 13.34% in an ABBA check. One TextVQA answer changes
capitalization. The [sm_75 default](../precision/turing-vision-default.md)
now selects FP16 after the varied teacher-forced image screens. Next
action, owner agent: profile the remaining warmed image path.
Owner TBD: broader model, Windows and concurrency checks.

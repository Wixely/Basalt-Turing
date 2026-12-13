# Turing MMStar sample and resident encoder

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

Sandstone and installed llama.cpp each answer 20 of 30 MMStar questions
correctly, with agreement on 27 answers. Keeping Sandstone's GPU image
encoder resident preserves all 30 of its answers and reduces encoding
time. This is an initial sample result, not an official full-benchmark
score or evidence of equal quality across tasks.

## Sample and scoring

The [official MMStar dataset](https://huggingface.co/datasets/Lin-Chen/MMStar)
is pinned to revision `bc98d668301da7b14f648724866e57302778ab27`.
The downloaded `MMStar.tsv` has SHA-256
`38a99f4a33743665e6990961a9a0072b07f7ac6a74d1555b43c4f82145377cb4`.
The selector groups all 1500 rows by sorted category name, shuffles each
group using `std::mt19937(42)` and GCC 13.3's `std::shuffle`, and takes
five per category before running either model. No sample is replaced.

| Category | Selected dataset indices | Sandstone | llama.cpp |
| --- | --- | ---: | ---: |
| Coarse perception | 89, 130, 146, 29, 86 | 2/5 | 2/5 |
| Fine-grained perception | 489, 449, 365, 392, 400 | 5/5 | 5/5 |
| Instance reasoning | 512, 513, 625, 684, 592 | 4/5 | 5/5 |
| Logical reasoning | 879, 987, 889, 976, 948 | 5/5 | 5/5 |
| Math | 1098, 1059, 1034, 1169, 1160 | 4/5 | 3/5 |
| Science and technology | 1397, 1354, 1394, 1340, 1484 | 0/5 | 0/5 |
| Total | 30 questions | 20/30 (66.7%) | 20/30 (66.7%) |

Science and technology is weak for both configurations on this selection.
Some published choices contain placeholders such as `nan` or `{}`; these
are retained unchanged. Each question keeps its published options and
adds an instruction to answer with the option letter only. Scoring trims
whitespace and compares the letter with the published answer. No model
judge or manual answer repair is used. Thinking is disabled in both.

The disagreements are index 592 (llama.cpp alone correct), 1160 (Sandstone
alone correct), and 1397 (both wrong with different answers). Thirty
questions cannot establish equivalence; one question moves the score by
3.33 percentage points. The existing NVFP4 pack and Q4_K_M GGUF also differ
in quantization, as in the [earlier comparison](turing-vision-quick.md).

## Shared input and runtime

One RTX 8000, 250 W limit, unlocked clocks, Linux, CUDA 13.0.88. Dense text
weights and image operations run on the GPU; native token embeddings stay
in host memory. No experts or vision CPU fallback are used. The original
idle text API remains resident throughout. FP16 K/V, context 4096, one
running request, drafting off, temperature zero, seed 42, normal EOS and
output cap 16 apply to both. llama.cpp uses eight CPU threads.

The shared native preprocessor resizes each selected image once to whole
32-pixel cells within 64 to 1024 image tokens. The resulting lossless BMP
bytes are supplied to both engines. Actual image counts range from 66 to
722, mean 173.2. All 30 full prompt-token counts match between engines.
Both report zero prompt reuse, and llama.cpp stops normally on every case.
The native chat uses the same question and empty thinking block as the
HTTP template. This is a fixed-resolution, short-answer subset evaluation.

Native source is `44775eacf`, executable SHA-256
`15d4ae27fba474a558dd4411b25158c992dcad85ec072b5f2d34d338813a84d5`.
The encoder executable has SHA-256
`b2b0c0015d67e009f4b226c8d7b4592339468987a5b9ebdd73c47a035722b2d6`.
llama.cpp is build 12977, commit `1579b0254`, with the same model, projector
and image as the [GPU image check](turing-vision-gpu.md), but image maximum
1024 and output maximum 16. Cached image and container identities are
unchanged. No additional model weights are downloaded.

## Resident encoder

The in-engine path frees its encoder region after each `ENC` command,
requiring allocation and weight upload on the next request. The existing
`basalt-vision --gpu --max-tokens 1024` process keeps its encoder on the
card. The text engine receives its rows through `--vision-external` and
`GENI`. Every image is encoded again; projected embeddings are not cached.
No engine kernel, model precision or weight format changes.

The resident process uses 1282 MiB in a process-level device-memory sample,
including its CUDA overhead. Startup loads and warms the encoder before
the text engine sizes its own memory. This trades retained VRAM for lower
request latency. The existing server supports a GPU sidecar for this model;
its configuration and image-token cap still need deployment verification.

Across all 30 consecutive requests, mean encoding time falls from 244.525
to 95.734 ms and mean complete time from 839.583 to 689.556 ms. All 30
responses remain identical and the resident score stays 20/30. These means
describe the sample runs; the alternating check below isolates one fixture.

| Mean complete time on the same last 29 questions | Milliseconds |
| --- | ---: |
| Sandstone, in-engine allocation per request | 835.447 |
| Sandstone, resident GPU encoder | 684.632 |
| llama.cpp | 699.070 |

The first request is excluded from all three rows above. llama.cpp's first
request takes 49240.620 ms, with a large initialization effect whose cause
is unisolated. Its all-30 mean is 2317.122 ms. The two native first requests
take 959.541 and 832.360 ms respectively. Loading and the resident encoder's
startup warm-up are excluded from request timings. These consecutive runs
do not establish a stable speed advantage over llama.cpp.

## Short alternating check

Dataset index 89, 240 image tokens, 310 prompt tokens, two output tokens
including EOS, is checked in A/B/B/A process order. A is the in-engine
encoder; B is the resident encoder. The first A and B measurements are
their initial requests in the 30-case runs; the second B and A each run
only this case in a fresh process. llama.cpp and the remaining questions
occur between those selected measurements. Power and placement stay as
above, with zero prompt reuse and the same frozen executables.

| Milliseconds | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| Image encoding | 264.839 | 124.486 | 123.595 | 270.843 |
| Generation request | 694.702 | 707.874 | 691.552 | 700.305 |
| Encoding plus complete answer | 959.541 | 832.360 | 815.147 | 971.148 |

Mean encoding time falls from 267.841 to 124.041 ms, 53.69% less time.
Mean complete-request time falls from 965.344 to 823.754 ms, 14.67% less
time. Generation means are 697.503 and 699.713 ms; this does not establish
a text-generation gain. All four replies are `A` and match the original.
This verifies the configuration gain on one image, not all resolutions.

## Evidence and remaining work

Private evidence retains the selector and client sources, exact commands,
manifest with questions and answers, processed-image and request hashes,
all responses and protocols, timings, source identities and summary.
Dataset payloads, processed BMPs, request bodies and executables are excluded
from the compact archive; the pinned dataset and retained selector reproduce
the fixtures. Archive SHA-256:
`b2ae71029a430997fce37fd68b757b4a0124ec91e0f97ac9e379cb3e463173ad`.
The off-machine copy and all 174 manifest entries verify. Downloaded TSV,
processed image copies, request bodies, embeddings and private benchmark
executables are removed after verification. Temporary containers remove
themselves; the live text API, model files and other services are unchanged.

Owner agent: use resident GPU encoding for the vision deployment candidate,
verify the server's image-token cap and measure a small high-resolution OCR
slice before API enablement. Owner TBD: broader accuracy, science/reasoning
coverage, image-plus-MTP, concurrency and Windows runtime.

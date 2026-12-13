# Turing image description spot check

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

Experimental Sandstone describes one controlled image correctly using its
existing CPU encoder and GPU text engine. The repeated request takes
3.32 seconds including encoding, against 2.68 seconds for installed
llama.cpp with its projector offloaded. Both descriptions pass all five
manual content checks. This is a functional spot check, with no general
vision accuracy or production-support claim.

## Fixture and configuration

A 512 x 384 PNG has a white background, the heading `VISION TEST`, a red
square on the left, blue circle in the center, green triangle on the right,
and `42` centered below. The image was drawn locally and visually inspected.
SHA-256: `5b6fe675fed37d2d86fb62baccb76a5f3b9667cefaba2fb39cd6ead39103d988`.
Both engines receive the same image and instruction:

> Describe this image in at most 60 words. Include the shapes, their colors
> and positions, and all visible text. Do not invent details.

One RTX 8000, 250 W limit, unlocked clocks, Linux, FP16 K/V, context 4096,
one request, temperature zero, seed 42, normal EOS, cap 128 output tokens.
Drafting and prompt reuse are off. The idle text API stays resident for
both engines; no other services are changed. Model loading is excluded.

Sandstone uses the deployed source `575f2b540`, with a private copy of
`src/dense/model.cpp` permitting vision for this experiment. The ordinary
Turing vision refusal remains in production. The existing `basalt-vision`
CPU encoder uses eight threads and the pack's embedded BF16 tower, capped
at 192 image tokens. The existing `GENI` path consumes its 192 projected
rows on the GPU. The two embedding files match byte for byte, SHA-256
`24f4b45568bad2c4554985568bb672b747d82669d5ed2bb4af20be05fb44a01d`.
No new CUDA kernel or GPU vision matrix implementation is introduced.

llama.cpp build 12977, commit `1579b0254`, uses the installed Q4_K_M model
and its separate projector. Arguments include `--mmproj`, `--gpu-layers 99`,
`--flash-attn on`, `--threads 8`, `--spec-type none`,
`--image-min-tokens 64 --image-max-tokens 192`, and one 4096-token slot.
Projector offload retains its enabled default. The native NVFP4 pack and
GGUF are the same installed text configurations as the
[256K comparison](turing-prompt-half-256k.md#method-and-provenance).

The instruction matches, but the manually constructed native chat prompt
contains 237 tokens versus llama.cpp's 236. Native output contains 48
tokens including its stop token; llama.cpp reports 56 completion tokens.
These are complete-answer timings with different answer lengths, not an
equal-token kernel comparison. The encoders and weight formats also differ.

## Timings

Two requests per engine in one process, Sandstone followed by llama.cpp.
These are consecutive spot checks, not ABBA performance evidence.
Sandstone's total sums its separately measured encoding and generation;
llama.cpp's total is the complete HTTP request span. Small orchestration
costs between native stages are excluded.

| Stage, seconds | Sandstone first | Sandstone repeat | llama.cpp first | llama.cpp repeat |
| --- | ---: | ---: | ---: | ---: |
| CPU image encoding | 1.232 | 1.192 | Included below | Included below |
| Generation request | 2.151 | 2.129 | 46.469 | 2.682 |
| Encoding plus complete answer | 3.383 | 3.321 | 46.469 | 2.682 |

Sandstone's request-to-first-token spans are 0.532 and 0.510 seconds after
encoding; adding encoding gives 1.764 and 1.702 seconds. The nonstreaming
HTTP test does not measure llama.cpp time to first token.

llama.cpp's first request is anomalously slow. Its reported prompt/decode
times are 35.226/11.237 seconds, falling to 0.508/2.170 on repeat. Lazy GPU
initialization or compilation is a possible cause, but is unisolated.
The first request cannot support a steady-state speed claim. Both llama.cpp
requests report zero cached prompt tokens; image-cache behavior is not
independently isolated. Startup is separate: approximately 17 seconds for
the native text engine, 1.3 seconds for its CPU encoder, and 32.7 seconds
until llama.cpp listens with its projector loaded.

## Description checks

Each answer correctly describes the red square at left, blue circle at
center, green triangle at right, heading `VISION TEST` and number `42`:
five of five manually scored checks for each engine. Neither introduces an
incorrect object. Both engines repeat their respective descriptions exactly
and stop normally. This single synthetic image does not measure photo,
document, counting, grounding or broader OCR accuracy.

## Evidence and remaining work

Sources, build commands, image, prompt IDs, full responses, protocols,
timings and hashes are preserved outside the repository. Archive SHA-256:
`e187a9d67fa8cdaf4deedf0a7ee96cad9014093915ebd7f772df9750b78286ff`.
The off-machine copy and all 42 manifest entries verify. Large embedding
buffers and temporary engine, library and probe objects are removed after
verification. Model files, the live engine and API configuration are unchanged.
No model or image downloads are needed; temporary containers remove themselves.

The [GPU follow-up](turing-vision-gpu.md) establishes that the existing
CUDA encoder already runs on the target. No new matrix implementation
is needed for this fixture. Owner agent: continue short image checks
against the CPU reference. Owner TBD: broader image quality, Windows
execution and production API vision enablement.

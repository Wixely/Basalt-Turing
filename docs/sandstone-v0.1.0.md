# Basalt for Turing v0.1.0 (Sandstone)

Experimental source prerelease, 2026-12-13. Tag `sandstone-v0.1.0`.

This port runs Qwen3.8-27B on a Quadro RTX 8000 48 GB under Linux
x86-64. The [quick start](../README.md#linux-quick-start) builds the
engine and image encoder, checks the model pack and starts a local API.
You supply the weights separately. No prebuilt binaries are included.

The project keeps the Basalt executable names and upstream engine version
0.7.1. The Sandstone tag identifies this port. Its source is based on
[Basalt](https://github.com/jesdga95/basalt/commit/d412c6faa129f22a3a650cd29328e7cfa0fcb0bd).
The [MIT license](../LICENSE) and [third-party notices](../THIRD_PARTY_LICENSES)
apply. The upstream author also contributed to the Q8 NVFP4 block products.
The benchmark notes refer to development revisions, some of which are
absent from the public source snapshot.

## What we verified

We checked 1,766 source, build and test files against Git and built
`basalt` and `basalt-vision` in an empty build directory with CUDA 13.0.88,
GCC 13.3, CMake 3.31.12 and Ninja. The build used the quick start options.
The RTX 8000 ran at 250 W with ECC on. We used the existing CUDA container
and verified model pack for the checks. We did not test a fresh dependency
installation or download the weights again.

| Check | Result |
| --- | --- |
| Native generation with MTP | The first token decoded to “ Paris”. The engine accepted 10 of 18 drafts across 16 generated tokens. |
| Chat and streaming | Both returned “Paris”. The stream ended with `[DONE]`. |
| Document questions | DocVQA validation rows 2051 and 4058 returned “Risk Science Center” and “Taste” with zero prompt reuse. |
| Large image upload | The server sent `100 Continue` and completed the request. |

These are functional checks. The [llama.cpp comparison](architecture/turing-current-comparison.md)
records separate runs, build flags, weights, timings and scoring. Text
comparisons include identical NVFP4 weights. Vision compares Sandstone
NVFP4 with llama.cpp Q4_K_M. The eight-page sample cannot establish
general accuracy.

## Limits

- Use one request slot. Concurrent image requests can change output.
- FP16 prompt products can change greedy predictions. The experimental
  512-row text option is off by default. See the [precision checks](precision/qwen38-27b.md#turing-512-row-prompt-option).
- An earlier run filled a 262,144-token context. Long-range recall and
  answer quality at that length remain unverified.
- This prerelease covers one GPU and one model. We have no runtime
  results for other Turing cards, Windows or the Blackwell path in this build.

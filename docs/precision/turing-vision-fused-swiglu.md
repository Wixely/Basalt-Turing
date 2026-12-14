# Turing prompt FFN scale fusion

Tested 2026-12-12 on one Quadro RTX 8000 at its 250 W power limit. The
Qwen3.8-27B native NVFP4 pack used FP16 K/V, a 4096-token context,
one request, a 512-image-token cap, no drafting, and no expert tier.

## Change

The Turing prompt product narrows activation rows before FP16 GEMM and
restores each row's power-of-two scale afterward. A feed-forward pair
previously restored the gate and up outputs in separate full-tensor
passes before SwiGLU. The new path carries the row exponents through
both products and restores each value inside SwiGLU. The same row
exponent is regenerated for each product on the same stream. The path
requires matching NVFP4 gate and up shapes; other products and the
Blackwell selection retain their existing path.

The stage map in [the FP16 screen](turing-vision-fp16-screens.md) found
32.319 ms of output scaling across 363 calls in one 504-row image
prompt. This fusion targets the feed-forward subset of those calls.

## Kernel parity and cost

The frozen 512 x 17408 feed-forward probe uses random gate/up values,
row exponents from -3 to 3, and two distinct post scales. All
8,912,896 FP32 outputs matched the three-kernel baseline bit for bit.
Against a pointwise double-precision CPU reference, 4,352 samples
spanning the tensor had maximum absolute error 2.64e-5 and maximum
relative error 5.15e-7. The probe checks the real feed-forward shape;
its values are synthetic.

At 250 W, warmed CUDA event ABBA timings were 506.0 to 512.3 us for
the two scaling passes plus SwiGLU, and 213.2 to 214.9 us for the fused
kernel. The logical traffic is 249.6 MB against 107.0 MB, or roughly
490 and 500 GB/s respectively at those timings. The changed
`dense_ops.cu` translation unit compiled for sm_75 in the engine build,
compiled for sm_120 in an isolated syntax check, and took 5.77 seconds
across the phases reported by `nvcc --time` for sm_75. Blackwell runtime
parity was not measured.

## Matched image requests

The final engine binaries were baseline SHA-256
`4f5c448e66b78cd9bc7ec1b26753eb1bba67f95f08afc02c68d7bea18b55ad03`
and candidate SHA-256
`0d6f638876eb6eaa882bf73673eb419f9708f8db0cd98763ce01dd58c6b81739`.
Both used the same image sidecar SHA-256
`de5562e345329189a9f3422866ccb63e2ef426aad1435ead4ba7b019306775de`.
The baseline source was fork revision `c8505c4b126c71124ff1ab3d2736a6eb16af4e9e`
in the private vision runtime snapshot; the candidate differs in the
five code files in this change. The archive retains both versions of
those files, build logs, binaries, configuration, requests and raw
responses.

Each leg used a new engine process, a warm document request, then the
same photo and document. Both images had zero prompt reuse. Times are
HTTP wall seconds; the prompt figures come from the engine log.

| Request | A1 | B1 | B2 | A2 | Mean saved |
|---|---:|---:|---:|---:|---:|
| Photo wall (s) | 0.968831 | 0.954314 | 0.956313 | 0.977165 | 0.017685 (1.8%) |
| Photo prompt (ms) | 767 | 749 | 750 | 767 | 17.5 |
| Document wall (s) | 1.312565 | 1.297979 | 1.297965 | 1.312645 | 0.014633 (1.1%) |
| Document prompt (ms) | 746 | 731 | 731 | 748 | 16.0 |

Both pairs of answers, prompt counts, generated counts and decode
times matched. The first pilot ABBA had a mixed photo wall result,
although its prompt stage improved; this final exact-binary sequence
resolves that request at the measured placement. Two images do not
establish a gain for every image size or prompt length.

The rebuilt candidate also returned the same answer and token counts
as the saved reference for all ten frozen TextVQA images. That
reference predates this exact baseline and used a different drafting
setting, so the strict paired answer check is the two requests above.

## Decode control and evidence

`basalt-bench -t conv -r 1 --seed 42 -o json -- --spec 0 --kv fp16
--max-context 4096` generated 1,072 tokens per build. The baseline
recorded 34.5306 ms/window and 28.9598 passes/s; the final candidate
recorded 34.5118 ms/window and 28.9756 passes/s. This single A/B
decode control shows no material change. The short image responses
also held at about 29 generated tokens/s.

The private 119-entry evidence archive has SHA-256
`50eb658dcfeb6ba6522386807b4e181490f739681e477af90fcd8a04ca93d712`.
It includes the probe, CPU error and ABBA logs, per-request times,
engine logs, source and binary hashes, exact inputs, and the final
source. The model pack SHA-256 is
`5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba`.
Temporary build trees and containers were removed after the archive
was verified; the installed text service was left running.

The 384-to-512-row product sweep in
[the 480-row record](turing-vision-prompt-480.md) already supports the
current dispatch threshold. The
[current llama.cpp comparison](../architecture/turing-vision-textvqa10.md#fused-prompt-build-against-installed-llamacpp)
is directional and retains a one-answer gap on the three-row slice.
Next action, owner agent: expand paired image quality and check the
on-demand service boundary before enabling vision by default.

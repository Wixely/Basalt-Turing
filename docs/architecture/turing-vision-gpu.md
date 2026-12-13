# Turing GPU image encoding

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

The existing CUDA vision encoder runs on the RTX 8000 without a new matrix
implementation. A direct preflight encodes the
[controlled image](turing-vision-quick.md#fixture-and-configuration) in
105 ms. The candidate enables the existing dense image path with FP16 K/V
and no drafting. The deployed text API remains unchanged.

## Implementation and reference checks

The shared encoder, its BF16 cuBLAS products and its CUDA primitives are
unchanged. The Turing model guard permits vision with FP16 and drafting
off; it still refuses vision with a quantized cache or drafter. The normal
build includes `basalt-vision`. Blackwell model selection is unchanged.

The existing vision reference test now opens an embedded `vision/mmproj`
section as well as a standalone projector. Its row-cosine check reads the
projector's output width instead of assuming 2560; this pack has width 5120.
The corrected test and existing primitive suite pass on the target.

Against the CPU encoder with BF16 input rounding, the 512 x 384 image
produces 192 projected rows. Relative L2 errors are 9.481e-8 at patch
embedding, at most 5.775e-3 at layer outputs, 8.153e-3 after the final norm,
and 4.105e-3 in final projected embeddings. Minimum row cosine is 0.99984.
All existing test tolerances pass. Five warm encodes average 90.3 ms and
the encoder reserves 957 MiB. This checks one fixture, not general image
quality; GPU and CPU embeddings are not bitwise identical.

## In-engine image request

One RTX 8000, 250 W limit, unlocked clocks, Linux, CUDA 13.0.88, eight
host threads, FP16 K/V, context 4096, one running request, no drafting or
prompt reuse. The idle original API stays resident throughout. Model
loading is excluded. The candidate source is based on `a077c19f9`.
Executable SHA-256:
`15d4ae27fba474a558dd4411b25158c992dcad85ec072b5f2d34d338813a84d5`.

The native client starts the engine with `--vision --spec 1`, requests
`ENC` for each image, then supplies its projected rows through `GENI`.
Encoding wall time includes attaching the encoder region and transferring
weights. The image, instruction and native chat prompt match the earlier
CPU check: 237 input tokens, temperature zero, seed 42, normal EOS and
cap 128. Each answer has 48 tokens including the stop token.

| Stage, seconds | First request | Repeat |
| --- | ---: | ---: |
| GPU image encoding, including transfer | 0.243411 | 0.245841 |
| Generation request | 2.141169 | 2.126275 |
| Encoding plus complete answer | 2.384580 | 2.372116 |
| Encoding plus time to first token | 0.765680 | 0.753566 |

Both descriptions exactly match the earlier CPU-encoded answers. All
five manual checks pass: the red square at left, blue circle at center,
green triangle at right, heading `VISION TEST` and number `42`.

A short text-only regression compares 64 greedy output tokens from the
unchanged deployed executable with the candidate. All output token lines
match, SHA-256
`e4ab9039aa1b8916e1543da3c69a76068b476818ae517aa46ed7b98309d03947`.
This does not replace broader text or image quality qualification.

## Fresh llama.cpp spot check

The same installed llama.cpp build and settings from the earlier test
receive the identical image and instruction after the native checks.
Its complete first and repeat requests take 47.935720 and 2.692052 seconds.
Repeat prompt/decode timers are 0.508946/2.179528 seconds. Both answers
again pass all five manual checks and match their earlier descriptions.
Both report 236 prompt tokens, 56 completion tokens and zero cached prompt
tokens. Image-cache behavior is not independently isolated.

The repeat is 2.37 seconds for Sandstone against 2.69 for llama.cpp. This
is a consecutive spot check with different formats, chat token counts and
answer lengths, as documented in the earlier report. It does not establish
an ABBA engine speedup or equal model quality. The recurring slow first
llama.cpp request remains unexplained; initialization or compilation is a
possible contributor, not a verified cause. No long-context benchmark runs.

## Evidence and remaining work

Commands, candidate patch and source snapshots, full responses, protocols,
parity, text regression, build records and hashes are retained privately.
Archive SHA-256:
`be8ffa00c072d620836fae1544d0839f0160b2fd604c9823e4eac4db21fb1792`.
The off-machine copy and all 67 manifest entries verify. Temporary probe
binaries and embedding buffers are removed after verification; one candidate
engine and the normal vision executable remain for follow-up. No temporary
containers remain, and the original API executable and settings are unchanged.

The [30-question MMStar check](turing-mmstar30.md) matches llama.cpp's sample
score and verifies a faster resident encoder configuration. Owner agent:
verify that mode and its image-token cap for deployment, then check a small
high-resolution OCR slice before API enablement. Owner TBD: broader image quality, image-plus-MTP,
quantized vision KV, concurrency, Windows runtime and production API enablement.

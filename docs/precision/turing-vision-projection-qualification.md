# Turing vision projection qualification

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

This record covers the off-by-default `SANDSTONE_TURING_PROMPT_480` candidate
that also routes NVFP4 projections with at least 5,120 output rows through
the shared Turing FP16 prompt product. It uses the packed Turing weight
converter and guarded FP16 image encoder. The [operation and initial API
screens](turing-vision-prompt-480.md) describe the implementation and earlier
measurements.

## Matched API timing

The RTX 8000 ran four fresh API processes in packed baseline (A), projection
candidate (B), B, A order. Each process loaded the same native Qwen3.8-27B
pack and guarded FP16 sidecar, then served the same warm-up, TextVQA photo,
DocVQA document and 64-token text request. Context was 4,096, the image
budget 512 tokens, KV cache FP16, concurrency one, and drafting off. Requests
used temperature zero and seed 42. Every request returned HTTP 200 with zero
cached tokens, and each request kind gave the same answer across processes.
The photo and document each generated three tokens; the text control generated
64 identical tokens. The GPU power limit was 250 W throughout.

| Complete HTTP wall time | A1 | B1 | B2 | A2 | Baseline mean | Candidate mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo | 1.075231 s | 1.044281 s | 1.042694 s | 1.075684 s | 1.075458 s | 1.043488 s |
| Document | 1.089647 s | 1.062082 s | 1.070667 s | 1.096665 s | 1.093156 s | 1.066375 s |
| 64-token text | 2.333229 s | 2.334790 s | 2.333625 s | 2.335531 s | 2.334380 s | 2.334208 s |

The projection candidate saved 31.970 ms (2.97%) on this photo and 26.782 ms
(2.45%) on this document. The text control differed by 0.173 ms in complete
wall time, within this run's spread. Reported prompt work fell from a mean
868.5 to 836.2 ms on the photo and from 848.5 to 819.8 ms on the document.
Reported text generation time was effectively unchanged. Post-run SM clock
samples were 1,620 MHz; temperatures ranged from 38.84 to 39.81 C. Model
load varied from 16.3 to 18.1 s, so load time is excluded from the request
comparison. These two images do not establish an overall vision speedup.

The packed baseline and projection engine SHA-256 values were
`78c84cb2770b71129a28480e74d7199aee9c220c7e3800db5b245e24ad07b4ad`
and `121f8bf90472855cf5e11053870b664a576c10cd995fc1da398763b7fc543e54`.
The private 45-entry archive contains the requests, responses, timings,
engine hashes, host samples and file checksum manifest. Its SHA-256 is
`378fe2f32c05f00a618f0ae3050bf301f4acfbefa82da4b814491c6d6e269430`.
The manifest passed `sha256sum -c`. Temporary containers were removed, and
the installed text API remained healthy.

## Saved BF16 answer comparison

The candidate's existing frozen-image responses were compared directly with
saved BF16 responses for the same pinned inputs. No BF16 timing run was made.
On 30 DocVQA items, both scored 25/30 by case-insensitive exact match and
28 answers were byte-identical. One difference was a leading space; the
other gave two different unsuccessful answers. On ten TextVQA items, both
scored 8/10 by the same diagnostic, with nine byte-identical answers. The
remaining answer differed only in capitalization. The candidate's 30
DocVQA answers also matched the earlier guarded FP16 run byte-for-byte.
The [FP16 quality record](turing-vision-fp16.md) and
[candidate screens](turing-vision-prompt-480.md) identify the frozen
selections and evidence.

This establishes no measured regression on these small selections. It does
not replace a broader image-quality check or a numerical quality test for a
default change. The full 417-conversation KLD suite would be costly for this
iteration; its [quality-suite guide](quality-suite.md) describes the corpus.

## Rejected four-value conversion screen

One short operation screen tried converting four NVFP4 weights per CUDA
thread instead of two. At the real 17,408 x 5,120 FFN shape and 494 prompt
rows, the existing two-value product took 2,187.859 us and the four-value
product took 2,339.920 us in baseline-then-candidate order. The latter was
6.95% slower. Both exited successfully with the same sampled CPU-reference
and MMQ error maxima. The separate MMQ controls varied by about 2%, so this
single pass is a rejection screen, not a precise speed estimate. The power
limit was 250 W, and post-run SM clock was 1,620 MHz.

The four-value edit was reverted. The isolated engine rebuilt to its prior
SHA-256 `121f8bf90472855cf5e11053870b664a576c10cd995fc1da398763b7fc543e54`.
No API or quality run was spent on the rejected change. The private five-file
source and result archive has SHA-256
`e8d6621df2fe7ae324348b85cf7e6c5af5db7671239287e5c11e5a69ca014523`.
The probe binaries were removed after their hashes were recorded, and its
temporary containers used `--rm`.

A second short screen changed only the conversion kernel's CUDA block size
from 256 to 512 threads. The same 494-row FFN product took 2,186.864 us
at 256 threads and 2,220.026 us at 512 threads. The separate MMQ control
moved by 3.79%, more than the product difference, so the 512-thread launch
has no supported gain. It was rejected without an API run. The private
five-file source and result archive has SHA-256
`a71e8d5f43588c294310c3718cb936a72cc8c329e1f63302ec9289d4ec374df5`.
Its probe binaries were removed; the installed API and isolated engine were
unchanged.

The paired API records show about 10 GiB of GPU headroom while the isolated
candidate and resident service are loaded. A converted-weight cache would
consume a substantial share of that for a partial reduction of the 118 ms
conversion group. The earlier [stage screen](turing-vision-stage-checkpoint.md)
already measured embedding-file read and hash under 10 ms per image and
image prefill over 630 ms. The existing GPU profile identifies the MMQ
products as the largest remaining prefill group.

## Rejected MMQ tile screen

An isolated RTX 8000 build changed the NVFP4 MMQ 128-token tile from 128
to 64 output rows while retaining 256 threads. The 1,024 x 5,120,
494-row operation probe stopped with a CUDA illegal memory access before
producing a timing or parity result. The writeback mapping assigns eight
warps enough rows for the original 128-row tile, so the unchanged thread
count is a likely cause. This candidate is rejected; it supports no speed
claim. The GPU power limit was 250 W. The private probe source and failure
record have SHA-256 values
`26e33c2d687014b1445a4568127036ea46e7ea26512f01095703d7a0d6365c39`
and `bb7a45a492f7bc255a67aef6ca2ba86b71ed6ffa13c9aa4f5603d3bcd13186ba`.
The original configuration hash was restored, the isolated engine rebuilt,
and the installed API returned HTTP 200. The rebuilt isolated binary has
SHA-256 `a402317921847101e22b4001218b784a4a7951ccb639f503739319d66ae72bea`;
its hash differs from the pre-screen binary, so runtime equivalence remains
unverified. Probe binaries were removed.

## Corrected MMQ tile screen

A second isolated build paired 64 output rows with 128 threads for the
128-token NVFP4 tile. One 1,024 x 5,120 product with 494 prompt rows ran
in baseline, candidate, baseline order at 250 W:

| Probe | Baseline 1 | Candidate | Baseline 2 |
| --- | ---: | ---: | ---: |
| MMQ product | 245.037 us | 364.278 us | 244.854 us |
| FP16 product control | 261.325 us | 255.261 us | 261.715 us |

All three probes exited successfully. The baseline MMQ output hash repeated;
the candidate hash differed. Its MMQ time was 48.7% above the baseline
mean, so the tile is rejected without an API or quality run. The private
source, raw outputs and screen record are in an archive with SHA-256
`b86221c195db3d7eabce7c28a725a051ce9a6b76860b50210b4c6a14078bb8b0`.
The baseline here is slower than the earlier 190.2 us MMQ and 209.3 us
FP16 screen at this shape. Both products moved, so the cause of the
cross-session difference remains unresolved; the two baseline legs in
this screen agree within 0.2 us.
The original configuration was restored and the isolated engine rebuilt.
The installed API remained healthy; temporary probe binaries were removed.

The saved packed-path GPU trace attributes 212.392 ms across 206
128-token MMQ calls, out of 381.054 ms
across all MMQ calls. The 8- and 24-token tiles account for the remainder.
These CUPTI kernel times serve for attribution because profiling adds
overhead. The trace CSV has SHA-256
`490b39220bdd1f5d939f632a3c81721f66fa13f0ee5b8e85c807ae2d984c8396`.

## Narrower MMQ token tile screen

An isolated build capped the NVFP4 MMQ token tile at 64; other formats kept
their selection. The same 1,024 x 5,120, 494-row probe ran at 250 W:

| Probe | Baseline 1 | Candidate 1 | Candidate 2 | Baseline 2 |
| --- | ---: | ---: | ---: | ---: |
| MMQ product | 245.667 us | 231.043 us | 242.074 us | 236.032 us |
| FP16 control | 261.734 us | 255.990 us | 259.891 us | 255.386 us |

The candidate mean was 236.559 us against 240.850 us for baseline. Their
ranges overlap. Both baseline output hashes matched each other, as did
both candidate hashes, but the two builds differed. The screen supports
no speed gain beyond spread, so no API or quality run followed. The private
source and raw output archive has SHA-256
`d92be417f3a5712d37a0c6708115ccb442cdbfe468aed3672f6515cbfee1448c`.
The original source was restored and the isolated engine rebuilt. The
installed API returned HTTP 200 and the temporary binaries were removed.

The restored sm_75 MMQ object reports 255 registers and a 56-byte stack
frame per thread for the 128-token kernel. The 64-token kernel still uses
255 registers. This gives a concrete reason to inspect occupancy and
register pressure before another tile-size experiment. The object SHA-256
is `c2ffd447df30943ef0509b6a75f07083c18d5a329184fa3112691b9a8798086b`.

## Register-limited MMQ screen

An isolated build raised the 128-token NVFP4 kernel's occupancy target
from one to two blocks while keeping its tile dimensions. The sm_75
object then reported 128 registers and a 184-byte stack frame per thread
for the active kernel, compared with 255 registers and 56 bytes before.
At 250 W, one 1,024 x 5,120, 494-row operation took 245.344 us with the
baseline and 304.717 us with the candidate. Their output hashes matched.
The 24.2% slowdown rejects this variant without an API run. The private
source and raw output archive has SHA-256
`503129ba88622b2fe29111a257d1433a40cd45942c7a1cb902a1555a9cb700d3`.
The original configuration was restored, the isolated engine rebuilt,
and the installed API returned HTTP 200. Probe binaries were removed.

## Retained-weight operation screen

A short isolated probe retained one converted FP16 matrix and ran the same
1,024 x 5,120 product with 494 prompt rows. At the 250 W power limit, two
fresh runs gave these times in microseconds:

| Run | Weight conversion | Retained FP16 product | Ordinary FP16 product | MMQ product |
| --- | ---: | ---: | ---: | ---: |
| 1 | 43.578 | 211.603 | 255.718 | 235.571 |
| 2 | 43.296 | 211.968 | 255.347 | 235.962 |

The retained product matched the ordinary FP16 output byte-for-byte across
505,856 values. It averaged 23.981 us (10.17%) faster than MMQ for this
operation. The ordinary FP16 time included weight conversion on every call.
Retaining this matrix costs 10 MiB of GPU memory. The probe did not measure
a full request, the number of distinct eligible matrices, or image quality
against the BF16 reference. Its private source and raw output archive has
SHA-256 `6d351ce6cf911847260b60e00bbe5dad4d5d90485de672c7d51b818162117c0c`.
The probe binaries were removed and the installed API remained healthy.

The installed pack lists 32 NVFP4-plane matrices at this shape. The Turing
load converts them to NVFP4 blocks, making all 32 eligible for a 320 MiB
cache. Another 12 matrices at this shape are Q8_0 and follow a separate path.
A guarded cache candidate compiled and loaded beside the installed API. One
uncached photo request returned HTTP 200 and the saved answer, with 843.2 ms
of reported prompt work and 1.580 s of HTTP wall time. This is a smoke
check, not a paired timing result. A repeat reused 527 prompt tokens and is
excluded from uncached timing. The candidate engine SHA-256 was
`ec7bbf8f876744aecbb5c47d11636b1b499189c4d660409cc9bd252ef803acc7`.
Its source, build log and responses are in a private archive with SHA-256
`73f7d297bdfb8d16b0a0b1552139f87522925f6fb2230e792fa61dbb2cd09de7`.
The isolated process and temporary sidecar copy were removed; the installed
API returned HTTP 200. No candidate code was retained in the repository.

At the measured operation difference, 32 products would save about 0.77 ms
per uncached image while retaining 320 MiB. This estimate is too small to
justify a long API comparison now.

## Retained FFN weight screen

The same short probe used the 17,408 x 5,120 FFN shape and 494 prompt rows.
Two separate runs at a 250 W limit gave these times in microseconds:

| Run | Weight conversion | Retained FP16 product | Ordinary FP16 product | MMQ product |
| --- | ---: | ---: | ---: | ---: |
| 1 | 686.362 | 1515.098 | 2216.557 | 3236.947 |
| 2 | 686.090 | 1506.736 | 2220.666 | 3241.648 |

The retained and ordinary FP16 outputs matched bit-for-bit across 8,599,552
values in each run. The ordinary FP16 path spent about 0.71 ms more per
product, consistent with the separate conversion timer. Sampled maximum
absolute and relative errors against double accumulation of the FP16
operands were 0.0000227 and 0.00000280. The MMQ output hash repeated.
MMQ took about 3.24 ms here, versus about 2.52 ms in an earlier session;
the cause of that cross-session difference is unresolved. The FP16 and
conversion timings in these two runs were close.

One retained FFN matrix costs 170 MiB. A 24-matrix cache would cost
4,080 MiB and, if each matrix is used once, save about 17 ms of direct
conversion work on this prompt. That is an estimate, not a request result.
The private source, build log and both raw outputs have SHA-256
`0d04d384b00f56efd3eee2460a80b66356c2694450402504241fcc197484b114`.
Temporary binaries and containers were removed.

The guarded [FFN cache check](turing-vision-ffn-cache.md) used 4080 MiB and
saved 13.354 ms of complete wall time on one matched photo. Its
[short final-build check](turing-vision-ffn-cache.md#short-answer-identity-check)
matched one photo, one document and a 64-token text response. The
[64K shared-host check](turing-vision-ffn-cache.md#shared-host-64k-memory-check)
failed K/V-pool admission with the fixed 4 GiB cache. The
[admission-aware revision](turing-vision-ffn-cache.md#admission-aware-cache)
then passed that 64K request with 19 matrices retained.
Before proposing a default, run broader paired image quality and the
applicable numerical quality gate. Owner TBD: Windows and Blackwell
runtime checks, concurrency and an equal-precision comparison with
llama.cpp.

## Current photo kernel screen

A short trace of the guarded build on the 534-token photo at 250 W returned
HTTP 200, the earlier answer and zero reused tokens. CUPTI dropped no
records. The raw CSV, request, configuration and logs are in a private
archive with SHA-256 `538d54f82890b21006434f01f8f96f2107f9e8f157a9a161777e91dc89402aa4`.

| Inferred FP16 product | Calls | GPU kernel time |
| --- | ---: | ---: |
| FFN gate/up, 17,408 rows | 126 | 133.863 ms |
| FFN down and output, 5,120 rows | 126 | 114.050 ms |
| GDN QKV, 10,240 rows | 48 | 37.264 ms |
| GDN gate, 6,144 rows | 48 | 26.452 ms |
| Attention Q, 12,288 rows | 15 | 11.867 ms |

The grid sizes and Qwen adapter imply these shapes; the CSV does not name
weights. The first two groups total 247.913 ms. Weight conversion took
163.272 ms across 363 calls, including 14.511 ms for 24 cache entries
at load. The later conversion calls took 148.761 ms.

The old packed trace's 381.054 ms MMQ total includes 92.670 ms of 8-wide
calls after its last FP16 GEMM. In the current trace, 128-wide MMQ took
5.292 ms across 32 calls; 24-wide calls took 65.655 ms before the first
FP16 GEMM and 8-wide calls took 93.040 ms after the last. Timing alone
does not assign every call to a request stage. Earlier one-shape J64,
row-tile and occupancy probes did not justify a kernel change.

The [FP16 operation screen](turing-vision-fp16-screens.md) found no useful
exact-output cuBLAS algorithm switch. A later paired
[larger-cache test](turing-vision-ffn-cache.md#larger-admission-aware-cache)
saved 8.318 ms across two documents while leaving little shared-host
VRAM free. A [same-run stage map](turing-vision-stage-map.md)
places the 24-wide and 8-wide MMQ calls in the text around the image;
the image rows are dominated by FP16 GEMM and weight conversion.

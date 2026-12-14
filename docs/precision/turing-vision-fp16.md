# Turing vision matrix experiment

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

The resident image encoder's BF16 cuBLAS products cost about 255 ms on a
494-token fine-print image. An sm_75 build that converts those products'
inputs to FP16 takes about 77 ms on the same image. The
[qualified sm_75 default](turing-vision-default.md) now selects this build
option. The running text service is unchanged; sm_120 still defaults to BF16.

## Scope and arithmetic

The option applies to the standard 1152-wide vision tower on sm_75. The
class-token, pooled and Hy4 towers keep their BF16 products. The encoder
converts matrix weights once while staging them and converts each BF16
activation into a reusable FP16 buffer before cuBLAS. Accumulation remains
FP32. A weight outside FP16's finite range refuses the experimental path.
The extra buffer raises resident encoder memory from about 1192 to
1208 MiB at the tested 512-token cap.

NVIDIA's [compute-capability table](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/compute-capabilities.html#tensor-core-operations)
lists FP16 but no BF16 Tensor Core input for sm_75. On the RTX 8000, one
encoder-shaped `1944 x 1152` by `3456 x 1152` product took 2.612 ms with
BF16 and 0.281 ms with FP16. A `1944 x 1152` by `4304 x 1152` product took
3.206 and 0.363 ms. These isolated GEMMs screen the arithmetic choice;
they do not measure a complete image request.

## Parity and quality

The new conversion kernel matched host FP16 conversion bit for bit on 37
and 8,366,976 BF16 inputs. On the large shape, its maximum absolute error
against the BF16 input was `2.98e-8`, maximum relative error with a `1e-3`
denominator floor was `2.98e-5`, and relative L2 error was `1.42e-11`.
It took 95.3 µs per call, moving about 351 GB/s. The existing CUDA kernel
suite passed. On a small real-model image, the complete encoder's output
had relative L2 error `0.009733` against the CPU reference and minimum row
cosine `0.99975`; all existing stage gates passed.

For the fine-print image, the option-off build reproduced the previous
BF16 embedding file byte for byte. The option-on build reproduced the
measured FP16 candidate byte for byte. Both produced 494 visual tokens.
The final source built for sm_120 with the option off; Blackwell runtime
behavior has not been tested.
The final finite-range guard was rebuilt on sm_75. Its sidecar SHA-256 is
`7ac047f087f5d8309d2409feba6723ad9139f05130a7f1814f2889b53fc3a805`.
The CUDA kernel suite passed, including conversion parity on 8,366,976
inputs at 96.7 µs per call. The fine-print image took 78 ms and produced
the same embedding bytes as the earlier FP16 candidate. This guard leaves
the tested model's staged weights and output unchanged, so the ten-answer
and ABBA runs below refer to that earlier byte-equivalent candidate.
Across 2,529,280 projected values, the candidate had relative RMSE
`0.009087` against BF16, mean absolute difference `0.001551`, and no
nonfinite values. The maximum absolute difference, `4.909`, was at a
reference value of `-121.867` and a candidate value of `-126.776`. This
outlier is about 4% of that reference value, so the small mean error alone
cannot establish visual quality.

The final option-on build answered nine of ten frozen TextVQA questions
with the same trimmed text as BF16. One answer changed from `Warning` to
`warning`. Under the previously stated case-insensitive diagnostic, both
builds match at least one annotation on 8/10 questions. The fine-print code
remained correct.

## Broader image screen

The guarded build was checked against two more fixed samples. The
[MMStar validation selection](../architecture/turing-mmstar30.md) was
reconstructed from its pinned dataset revision. Its manifest and all 30
preprocessed image hashes match the earlier BF16 resident run. The same
resident harness, model pack, prompt and 1024-image-token cap produced all
30 answers unchanged with FP16.

Thirty single-page document questions were selected before either build ran
from [DocVQA validation](https://huggingface.co/datasets/mm-eval/DocVQA)
revision `1793c0ae6e2858b2d41834558dac59b35d507d17`. Row indices are
`floor((i + 0.5) * 5349 / 30)` for `i = 0..29`. All 30 image hashes and
published answer lists are frozen in the private manifest. The same 512-token
image budget, API configuration and request files were used in separate
BF16 and FP16 processes. All 60 requests returned HTTP 200, with no reported
prompt-cache hits or length-limited answers. Document images range from
808 to 3092 pixels wide and 1077 to 3278 pixels high.

| Fixed sample | BF16 | FP16 | Changed trimmed answers |
| --- | ---: | ---: | ---: |
| TextVQA scene text, 512-token cap | 8/10 | 8/10 | 1, capitalization only |
| MMStar, 1024-token cap | 20/30 | 20/30 | 0 |
| DocVQA documents, 512-token cap | 25/30 | 25/30 | 1 |

The DocVQA count uses case-insensitive exact match against any published
answer after trimming whitespace. On its one changed answer, both builds
miss exact match. A diagnostic normalized edit-distance score with the
usual 0.5 cutoff is 0.8913 for BF16 and 0.9146 for FP16; the entire
difference comes from that case. The score follows the
[ANLS calculation](https://github.com/google-research/pix2struct/blob/main/pix2struct/metrics.py),
with whitespace trimmed before comparison. This small, evenly spaced
selection does not establish full-benchmark equivalence. More varied pages,
larger image budgets and concurrent requests remained unqualified at this
checkpoint, so the build option stayed off then.

The private DocVQA archive includes the 30 image bytes, their SHA-256
manifest, exact requests, 60 responses, process logs, timings and per-case
exact-match results. Its off-machine SHA-256 is
`30afca324cb8907cf69369027707206daa1606dd6dff81dc4ea590528961d62b`.
The paired MMStar output and source snapshot are in a second
off-machine archive, SHA-256
`6e452a4fb936a8466d4730cbca5c83cb0ccf25707b75bc0f2d70d0b649a1660d`.
The recreated MMStar images and 59.6 MB source file were removed from the
test host after their hashes and output were checked.

## Latency

One resident sidecar, 512 image-token cap, RTX 8000 at 250 W:

| Complete image encode | BF16 | FP16 candidate |
| --- | ---: | ---: |
| Three repeated runs | 256, 255, 255 ms | 78, 77, 77 ms |

Three fixed TextVQA requests ran after a separate fine-print warm-up in
each fresh process. API configuration, model, input bytes and question
order were held constant. The process order was BF16 / FP16 / FP16 / BF16:

| Process | Mean complete response |
| --- | ---: |
| BF16 A1 | 1.341572 s |
| FP16 B1 | 1.162210 s |
| FP16 B2 | 1.164274 s |
| BF16 A2 | 1.343090 s |

The combined mean falls from 1.342331 to 1.163242 s, a 179.089 ms or
13.34% reduction. The first request after load varied from 11.5 to
15.6 s across these processes, so the data does not establish a startup
gain. The complete ten-question candidate run averaged 1.178855 s, but
that run was not part of this ABBA comparison. The installed llama.cpp
check uses different quantized weights and was not repeated here.

The DocVQA quality run also gives a timing screen. It ran BF16 once, then
FP16 once, so these means do not establish an ABBA performance claim:

| Mean for 30 document requests | BF16 | FP16 |
| --- | ---: | ---: |
| Complete HTTP wall | 1508.750 ms | 1316.654 ms |
| Engine prompt work | 975.610 ms | 975.227 ms |
| Engine output work | 179.307 ms | 172.727 ms |
| Wall minus reported engine work | 353.833 ms | 168.701 ms |

The remainder crosses process timer boundaries. It includes image work,
file and embedding transfer, API handling and scheduling. A separate
resident-sidecar check of three selected document JPEGs reported 109, 93
and 99 ms with FP16 at the 512-token cap. Prompt reading is the largest
reported stage after this encoder change. It needs a direct per-step profile
before choosing the next optimization. The DocVQA archive retains the
per-request timing subtraction and direct encoder log.

The private off-machine archive contains exact requests, responses, four
server logs, build logs, test output, source snapshots and the timing
record. Archive SHA-256:
`ddd2aa263d59ba49cf3edb5a4575511088b9e1ba787b78438b3a29ffe6136b5f`.
All 73 archive entries and the copy checksum verify. The temporary test
containers and duplicate input images were removed. The original text API
remains running with images disabled.

## Refreshed-source smoke check

Measured 2026-12-11 at 250 W. Nineteen locally changed source files were
copied over a separate test checkout. The transfer archive matched SHA-256
`086192956dafb69ac50aebe9046fb49fdafd10559d57957b603045e5f55680bd`
on both machines. The existing sm_75 CMake cache produced engine and
vision sidecar binaries; their SHA-256 values are
`217faf3b8e6b43ce0fb7ba05b5722735a66f8904bee39f3943f1ac83457574eb`
and `d385b82a854225515838412ccc6746d423cea19d788efe1076a007f173ad9652`.
The cache has the experimental prompt and retained-weight options enabled.
Later inspection found that the cache had its vision FP16 option off and
had retained stale engine objects after the source copy. These binaries
support a smoke check, not a fully rebuilt current-source FP16 comparison.
Git blob hashes, with Windows line endings normalized, matched the local
committed tree for all 1,290 tracked files under the root build file,
`cmake/`, `include/`, `src/`, `serve/` and `tools/vision/`. The source
snapshot for those paths is `0b1489508`; subsequent commits through this
check changed documentation only. This check does not cover other paths.

Two frozen DocVQA requests at the 512-token image cap returned HTTP 200,
matched the saved guarded FP16 answers and used the same 525 and 542 prompt
tokens. The engine reported 751.8 and 771.8 ms of prompt work, versus 765.0
and 788.0 ms in the earlier run. These unpaired calls do not establish a
speed gain. The first call took 9.237 s end to end while the model finished
loading; the second took 1.422 s. The test container and transfer archive
were removed, and the installed text API returned HTTP 200.

Next action, owner agent: profile the remaining image path and expand
quality coverage before changing the Turing default. Owner TBD: Blackwell
runtime, Windows and concurrent vision requests.

## Current clean-build document check

Measured 2026-12-11 on the RTX 8000 at 250 W. The clean vision engine and
guarded FP16 sidecar answered the frozen 30-document DocVQA selection at
the 512-token image cap. All 30 requests returned HTTP 200, stopped normally
and reported zero cached tokens. Case-insensitive exact match against the
published answers was 25/30, the same as the earlier guarded-sidecar run.
Twenty-nine answers matched that run byte for byte. The changed answer on
row 10 remained incorrect; no previously correct answer regressed.

Complete HTTP time averaged 1.123 s, ranging from 0.934 to 1.424 s.
Reported prompt and generation work averaged 799.62 and 190.87 ms.
An excluded warm-up was malformed and returned HTTP 400; the following
30 requests succeeded. A later five-image request and a repeated document
request also returned HTTP 200. The earlier document run averaged 1.102 s,
but it had a valid warm-up and was not paired with this run. These figures
do not establish a speed change.

The engine SHA-256 was
`fc22591430cc5ae747d2a39e6fb87388641fe49549989ce444dbca45e32c44a9`.
The private evidence archive contains input checksums, responses, timings,
server logs and GPU readings, with SHA-256
`4dc368519703a9f851adfba792c7006c8b9b77d24f747a2038a825ff23c650c5`.
The temporary container auto-removed, the vision endpoint closed, and the
installed text API returned HTTP 200. Free GPU memory returned to 27,746 MiB.

Next action, owner agent: isolate the remaining prompt cost with a short
profile, then qualify broader document quality before enabling vision by
default. Owner TBD: Windows and Blackwell runtime checks.

## Paired answer-distribution probe

Measured 2026-12-12 on the RTX 8000 at 250 W. Review 2026-12-19. A BF16
encoder was built from the deployed source with the FP16 option off. The
fused engine, model, document image, 1024-token image cap and request
settings matched the deployed FP16 service. Both runs reported 1,003
prompt tokens, zero cached tokens and the same answer, `Simon & Spitalli`.
All five answer tokens kept the same top choice.

The API returned the top 20 token probabilities at each answer position.
For tokens present in both lists, the remaining mass was placed in one
bucket. BF16-to-FP16 KL divergence averaged 0.000652 nats across the
five positions; the maximum was 0.002086 nats. The shared lists covered
at least 97.5% of the probability mass at each position. This coarse KL
is a lower bound for those positions, and five tokens from one answer
cannot qualify a precision default. Cold load times varied, so this
probe makes no speed claim.

The BF16 sidecar SHA-256 was
`815ef302945d28fe52b7108c1d222765fc2ee791b9331abcfe187e9cfee18ee6`;
the deployed FP16 sidecar SHA-256 was
`ca63acf09b61bfb809439e1db92c59da3eb814f29d591d3035b194c669a5f6d5`.
The private evidence archive SHA-256 is
`e443e67d268d56cc0d5a400d75b317838c0ea01e94e20162fec3e1619db514d3`.
It retains both responses, the image request, build settings, hashes,
analysis code and the BF16 binary. The temporary container auto-removed,
its build tree was deleted, GPU use returned to 17,625 MiB and the text
API remained healthy.

Next action, owner agent: score paired distributions across a fixed
image sample before changing the Turing build default. Owner TBD:
concurrent vision requests, Windows and Blackwell runtime checks.

## Ten-document paired distribution screen

Measured 2026-12-12 at 250 W. Review 2026-12-19. Ten DocVQA validation
rows were fixed before this run: 0, 3, 6, 9, 12, 15, 18, 21, 24 and 27
from the existing 30-page selection. Both precisions used the same fused
engine, model, inline image bytes, prompts and 1024-token image cap.
All 20 requests returned HTTP 200 with matching prompt-token counts and
zero cached tokens. Answers were identical on all ten pages and matched
the published answers on this selection in both builds.

| Paired answer rows | BF16 against FP16 |
| --- | ---: |
| Same top choice | 53/53 |
| Mean coarse KL, BF16 to FP16 | 0.001402 nats |
| Case-bootstrap 95% interval | 0.000287 to 0.003798 nats |
| Largest row KL | 0.044869 nats |
| Lowest shared top-20 mass | 98.72% |
| FP16/BF16 perplexity on the same picked tokens | 1.000256 |

The KL calculation groups tokens missing from either top-20 list into
one residual bucket and normalizes rounded probabilities. It is a
coarse lower bound. The rows are generated answer tokens, not the
teacher-forced full quality suite. The fixed FP16 then BF16 process
order also cannot support a new speed claim. This screen strengthens
the opt-in quality evidence but does not close the default gate.

The private evidence archive SHA-256 is
`506bec3312d356640fedcee9f7fec0b692e33a822827fda62f52c19544955849`.
It retains the exact requests, responses, token probabilities, analysis,
build hashes and BF16 sidecar. The temporary container auto-removed,
the generated payloads were deleted, GPU use returned to 17,625 MiB
and the text API stayed healthy.

The [teacher-forced image screens](turing-vision-score.md) kept all 83
top choices across documents and MMStar. The [sm_75 default](turing-vision-default.md)
uses that evidence and the paired speed check. Next action, owner agent:
profile the remaining warmed image path. Owner TBD: concurrent vision requests,
Windows and Blackwell runtime checks.

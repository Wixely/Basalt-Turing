# Turing vision prompt stage map

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

A short RTX 8000 capture aligned native prefill boundaries with CUPTI
kernel timestamps for the same 534-token photo. The process used the
Qwen3.8-27B native pack, FP16 K/V, 4096 context, one request slot, the
480-row prompt path and the guarded FFN cache at 250 W. One warm-up image
preceded the photo. The photo returned HTTP 200, ` Dakota Digital`, three
generated tokens and zero cached prompt tokens. CUPTI dropped no records.
The temporary instrumented engine SHA-256 was
`ff93f1109d412317fd6b27637adf7c3d13e2bfd43bcbc2593e88a9c32ebc3a6e`.

| Native prefill call | Wall | GPU kernel sum | Largest kernel groups |
| --- | ---: | ---: | --- |
| 20 text tokens before image | 76.071 ms | 74.372 ms | 24-wide MMQ 68.062 ms |
| 504 image rows | 648.773 ms | 631.929 ms | FP16 GEMM 322.943 ms; weight conversion 148.380 ms; 128-wide MMQ 5.983 ms |
| 3 text tokens after image | 54.082 ms | 52.217 ms | 8-wide MMQ 46.619 ms |
| 6 final text tokens | 56.296 ms | 54.350 ms | 8-wide MMQ 48.452 ms |

The four wall times total 835.222 ms, close to the API's 835.4 ms of
reported prompt work. The kernel sums count durations of launches whose
CUPTI timestamps lie within each native call; they are not wall time.
The image stage also spent 12.804 ms quantizing for MMQ and 141.818 ms
in other kernels. Kernel names and template widths identify the MMQ
groups; the trace does not name individual model weights. The
[image-stage breakdown](turing-vision-image-stage-detail.md) resolves
the largest kernels in that remaining group from the saved CSV. The
private source patch, build log, request, response, markers and CSVs
have SHA-256
`8993dbd5d4488992bd2048d5080e5386872a1bc2c88ee5a7d401e1ec8b587e23`.
The original test binary was restored and the installed API returned 200.

The 24-wide and 8-wide MMQ work belongs to the text around the image.
Within the image rows, FP16 GEMM and weight conversion dominate this
request. The existing [media-only checkpoint option](turing-vision-stage-checkpoint.md)
merges the two suffix calls, which earlier short screens measured at
about 50 ms less prompt work while retaining image checkpoint reuse.

Of the image stage's 339 weight-conversion launches, 165 share the
17,408 x 5,120 value count and take 100.620 ms. The other three value
counts take 24.042, 17.256 and 6.462 ms. The existing
[paired converter](turing-vision-prompt-480.md#paired-weight-conversion-screen)
already beat four- and eight-value thread variants. A short operation
screen should test whether conversion can overlap an independent product
before changing the request path.

## Conversion overlap operation screen

A private CUDA probe used two independent 17,408 x 5,120 weight matrices
and 494-row FP16 products. Its serial path converted and multiplied each
matrix in order. The second path converted the next matrix on another
stream while the first product ran. Both output matrices matched bit for
bit across 17,199,104 float values. The first serial/overlap/overlap/serial
pass took 4.0755/3.9307/3.8526/3.3291 ms per pair. After longer warm-up,
the pass took 3.7107/3.2859/3.2915/3.2997 ms. The SM clock sampled at
1,230 MHz before the latter pass and 1,620 MHz afterward. The slow first
serial leg suggests clock ramping; the later three legs were close. This
screen gives no evidence that a second conversion stream speeds the
request path. The probe source, build and raw output archive has SHA-256
`ac077c47c5a31773efa4cf495130a20b421d7eae6ac19dd6101c0b20b3dc9813`.
Its temporary container and binary were removed; the installed API
returned 200.

## Pooled-fix overlap with media-only checkpoints

The exact pooled-state fix from `18eafd79d` was built with the FFN cache
and `--image-media-only-checkpoint`. A warm-up preceded one document
request; the photo entered while it decoded. Both returned HTTP 200 with
zero cached prompt tokens. The document gave the full 13-token phrase
` Cigars - Pipes - Lighters - Smokers Accessories`; the photo gave
` Dakota Digital` in three tokens. At 250 W, their reported prompt times
were 821.3 and 762.4 ms. The candidate binary SHA-256 was
`bd32b77c2576b63c0c5e5d98125877b3ebef2d62f13d1072cd9158c6eaa13119`.

The saved flag-off overlap used the same source patch in an earlier build
(`d09852f7227e0fa1579dbf525778142b7aaeb35f8536cbab8cfeffe352974fd9`);
it reported 885.8 ms for the document and 808.4 ms for the photo. These
separate-process differences are diagnostic. The earlier
[controlled checkpoint screen](turing-vision-stage-checkpoint.md#off-by-default-setting)
supports a roughly 50 ms prompt gain on isolated photos. This short
overlap shows that the previously truncated document is complete with
the pooled fix and the checkpoint option together; it does not cover
all overlapping request orders. The private configuration, build and
response archive has SHA-256
`d672d03e51a9923437f43d9bd72476fe990c0bfba96cd3d9c6d0bd713f9fe489`.
The test binary and source were restored, no temporary containers remain,
and the installed API returned 200.

## Reverse-order and repeat control

Two fresh processes used the same pooled-fix binary, pack, sidecar and
250 W limit; their only configuration difference was the media-only
checkpoint flag. After a warm-up, the photo started first, the document
followed 0.4 s later, and the photo ran again after both completed.
Every request returned HTTP 200. Both processes gave the same complete
photo and document answers with three and thirteen generated tokens.

| Request | Prompt work, flag off / on | Complete wall, off / on | Reused tokens, off / on |
| --- | ---: | ---: | ---: |
| Photo first | 1102.0 / 1057.5 ms | 2.389 / 2.302 s | 0 / 0 |
| Document second | 804.0 / 759.1 ms | 2.367 / 2.280 s | 0 / 0 |
| Photo repeat | 79.7 / 87.3 ms | 0.234 / 0.217 s | 527 / 524 |

The flag-on process followed the flag-off process, so these times are
diagnostic. The first photo's reported generation took 958.4 ms with the
flag off and 913.6 ms with it on, despite only three output tokens.
The concurrent document prompt is a plausible cause of that stall;
this control does not isolate it. The repeated photo reused all 504
image rows under both policies. The private configuration, requests,
responses and logs have SHA-256
`7f4b05ada79937c10f7e81a1f5ab2f59d78756f829a47754d65c774ca1ffb6d7`.
The original binary was restored, the containers were removed, and the
installed API returned 200.

The media-only setting remains opt-in. The existing
[ABBA](turing-vision-stage-checkpoint.md#matched-photo-timing) and
[frozen answer](turing-vision-stage-checkpoint.md#frozen-photo-and-document-screen)
checks, plus these two pooled arrival orders, support trying it
for RTX 8000 image Q&A with the recurrent-state fix. A same-build ABBA
and wider concurrency checks remain before making it the default.

## Decode window before image prefill

A flight-recorder capture of the photo-first pair found a roughly 892 ms
decode gap. The document's text prefix and full image prefill ran between
two photo tokens. The photo's ordinary decode windows took about 35 to
40 ms. The recorder dropped no events. Its private input, configuration,
trace and response archive has SHA-256
`188a411687418af0c0e87971c5f3974767f1da4b570463dd8d256f65e84b4747`.

`--image-prefill-yield-window` lets one ready batch window run immediately
before an image block enters prefill. The serving option defaults off.
It uses the shared scheduler; no model kernel or weight path changes. A
private one-window source screen with the pooled-state fix and media-only
checkpoints gave 1.583 s for the photo and 2.316 s for the document.
The earlier flag-on process without the window gave 2.302 and 2.280 s.
Those separate-process timings are directional, not an ABBA result. The
private patch, build and raw responses have SHA-256
`2acf9237e1a2c9e0496e192e5f3f85d58a00b2bca784a2bcb11d58add28b2cfa`.

The opt-in option compiled on the RTX 8000 and passed one short pair
in each arrival order at 250 W, with two request slots, 4096 context,
FP16 K/V, the FFN cache, media-only checkpoints and no drafting. A warm
request preceded the pairs. Both orders returned the same complete
photo and document text as the earlier screens, with three and thirteen
generated tokens and zero cached prompt tokens.

| Arrival order | Photo wall | Document wall | Largest reported gap |
| --- | ---: | ---: | ---: |
| Photo, then document | 1.602 s | 2.335 s | 120.2 ms |
| Document, then photo | 1.398 s | 2.078 s | 762.5 ms |

The reverse-order gap remained because the option cannot interrupt an
image block already in prefill. These short runs establish output and
scheduler behavior for the tested requests; they do not establish a
general speedup or wider concurrency quality. The private configuration,
build, requests, responses and logs have SHA-256
`4ead2eafc0d3035db5e5fe49bb3a461ca80b68fc80a17f80f5a8e3c33d96a5f4`.
The test binary was restored, the temporary container was removed, and
the installed API returned 200.

The same binary (`bc2c3b67cf3b4c084dfcae4f551b8d77ad73b766c4da60ba490598e4f22ce81a`)
was then run with the option off. Its 250 W placement was 14.0 GiB
on the GPU and 2.4 GiB in RAM, matching the option-on process. The
option-on run came first; both processes received a warm image request
and the same two request pairs. Every response matched in text, token
count and zero cached prompt tokens.

| Arrival order | Photo off / on | Document off / on | Largest gap off / on |
| --- | ---: | ---: | ---: |
| Photo, then document | 2.304 / 1.602 s | 2.283 / 2.335 s | 842.8 / 120.2 ms |
| Document, then photo | 1.356 / 1.398 s | 2.071 / 2.078 s | 844.5 / 762.5 ms |

This same-build control supports the photo-first scheduling gain and
shows a 52 ms document wall cost in that pair. The run order was on,
then off, so it remains a short screen rather than ABBA evidence. The
private configurations, build identity, raw responses and logs have
SHA-256 `0f5cd5bd7a9d1b0a9381a3cfdb8942ff4d42b4c5df11d4670068bc10b9387137`.
The original binary was restored, no temporary containers remain, and
the installed API returned 200.

## Paced image prefill screen

The dense image adapter keeps the image grid in one call, then divides
its rows into model chunks. A private candidate ran that call on the
existing low-priority prompt stream and paced its layers beside active
decode windows. It retained the full grid and deferred the image's
rotary-position adjustment until the final chunk. The shared serving
loop used the existing worker scheduler; other models kept their normal
image path. The candidate binary SHA-256 was
`8cb8aaaade46dde48123854262ec8a2e34341e5197364a445680448d8946ecf6`.

At 250 W, FP16 K/V, two slots and the same image budget, a warm-up
preceded one uncached pair in each arrival order. Both answers and
generated-token counts matched the earlier option-on screen. Separate
processes were used for the two orders to avoid prompt-cache reuse.

| Arrival order | Existing option: photo / document | Paced candidate: photo / document |
| --- | ---: | ---: |
| Photo, then document | 1.602 / 2.335 s | 1.584 / 2.316 s |
| Document, then photo | 1.398 / 2.078 s | 1.986 / 2.667 s |

The reverse-order candidate still reported a 762.0 ms decode gap,
close to the existing option's 762.5 ms. Its roughly 0.6 s wall cost
in both requests makes this path unsuitable for the current candidate.
A later cache-hit pair in the first process was excluded from the table.
These are short separate-process screens, not ABBA. The private source
patch, build, configurations, responses, traces and logs have SHA-256
`e1a7ac4988668c76ddd5b05df326836dfa541ba9f6b20fca40f6dd6a21acd2a9`.
The candidate was discarded, the original binary restored, the
temporary containers removed, and the installed API returned 200.

Next action, owner agent: locate the dominant image-prefill products
and their conversions in one uncached request, then screen a targeted
operation change before another API comparison.
Owner TBD: Windows and Blackwell runtime qualification.

## Image budget and 432-row cutoff screen

At 250 W, a private build combined the pooled-state repair, the opt-in
image scheduling window and the guarded FFN cache. Each process warmed
its encoder before an uncached photo-first pair. The 512-token control
and the 384- and 448-token runs used the same binary. A separate 448-token
build lowered the cached FFN and FP16 prompt-product cutoffs from 480 to
432 rows. These short, separate-process runs do not establish an ABBA gain.

| Image cap and prompt cutoff | Photo wall | Document wall | TextVQA exact match |
| --- | ---: | ---: | ---: |
| 512 / 480 | 1.602 s | 2.335 s | 8/10 |
| 384 / 480 | 1.389 s | 2.092 s | 7/10 |
| 448 / 480 | 1.597 s | 2.408 s | targeted answer correct |
| 448 / 432 | 1.468 s | 2.160 s | 8/10 |

All pair responses matched in text, token count and zero cached prompt
tokens. The 384-token cap lost a previously correct TextVQA answer. The
432-row candidate kept the ten-question score, but its 30-document
exact-match score fell to 23/30 against the saved 512-token FP16 baseline's
25/30. That baseline used an earlier build, so this is a quality screen
rather than an isolated cutoff comparison. Ten document answers changed;
three previously correct answers became incorrect, while one previously
incorrect answer became correct. No document request reported a prompt-cache
hit. This quality loss rules out the combined
448-token cap and 432-row cutoff for deployment. It does not isolate which
of those two changes caused the loss.

The 432-row binary SHA-256 was
`1fe57330ba9a31e8e3dd59f864dbf66d49358f3f20e63e6f5e22fe8de73bb81d`.
The private 59-entry archive contains the patch, configurations, responses,
timings and logs. Its SHA-256 is
`15d2bfd9085b83a3f41134f2e6a47699eb6cb351abd6dcca191a13b583ac05fe`.
The source and original binary were restored, the temporary container was
removed, and the installed text API returned HTTP 200.

## Cutoff isolation at 512 and 448 tokens

The 432-row build was repeated at the original 512-token image cap. All ten
TextVQA answers and all 30 DocVQA answers matched the saved 512-token
responses byte for byte; the scores remained 8/10 and 25/30. Every document
request reported zero cached tokens. In one fresh-process photo-first pair,
the 432-row build took 1.528/2.262 s for photo/document; the 480-row
control took 1.534/2.266 s. Both returned the same answers and 534/524
prompt tokens. The roughly 6/4 ms differences do not support a speed gain.
Those images already clear the existing 480-row threshold.

At a 448-token cap, the unmodified 480-row control scored 23/30 on the
same DocVQA slice. The 432-row build also scored 23/30. Both lost the same
three formerly correct answers and gained one formerly incorrect answer
relative to the saved 512-token responses. The two builds differed in two
other document answers, both still incorrect. The cap accounts for the
measured score loss; lowering the cutoff did not change that score.

A short 480-token midpoint with the 432-row build kept TextVQA at 8/10
and three targeted documents correct, including all three that had failed
at 448 tokens. One already incorrect document answer changed. Its uncached
photo-first pair took 1.487/2.211 s with 489/505 prompt tokens. This
separate-process timing is about 40/50 ms below the 512-token candidate;
the later [30-document quality screen](turing-vision-image-budget.md)
found a guarded FP16 accuracy loss at 480 tokens.
The original source and binary were restored, all temporary containers
were removed, and the installed API returned HTTP 200. The private
146-entry evidence archive has SHA-256
`7a2127b4d15d77614c3e0198d8269bc3da7148affe04f87faf3c9ab8cee995cd`.

The [half2 conversion screen](turing-vision-converter-half2.md) follows the
trace's 165 conversions of the 17,408 x 5,120 shape. Keep the 512-token
image cap while the queued two-slot image path is qualified. Owner agent:
check that overlap and the broader frozen vision answer slice before
enabling a vision API.

The [bounded decode turn](turing-vision-bounded-drain.md) then reduced the
reverse-order gap in a short two-slot screen. It remains opt-in pending
longer-answer and cancellation checks.

A [two-stripe GDN screen](turing-vision-gdn-screen.md) found that larger
recurrence blocks slow the measured prompt operation on this card.
The [request-order screen](turing-vision-request-order.md) found no
engine prompt gain from placing the image before its question.

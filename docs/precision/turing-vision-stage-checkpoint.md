# Turing vision stage and checkpoint screen

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

The off-by-default projection candidate was timed in one loaded RTX 8000
process with the guarded FP16 image sidecar. Temporary native timestamps
covered the embedding-file read and hash, the image-row prefill call and
each text-prefill call. One warm-up image preceded a pinned TextVQA photo
and DocVQA document. All requests returned HTTP 200 with zero cached tokens.
The instrumented engine SHA-256 was
`797db794a87bbb448c17ab6cb2c7c6c9b549d641454fb3a824d6e5357021068e`.

| Complete response stage | Photo, 504 image rows | Document, 494 image rows |
| --- | ---: | ---: |
| Embedding-file preparation, including read and hash | 12.230 ms (1.2%) | 9.276 ms (0.9%) |
| Image-row native prefill | 651.830 ms (62.4%) | 632.063 ms (59.7%) |
| Text native prefill, three calls | 184.487 ms (17.7%) | 185.097 ms (17.5%) |
| Reported generation | 69.000 ms (6.6%) | 69.100 ms (6.5%) |
| Remaining API and sidecar time | 127.407 ms (12.2%) | 163.526 ms (15.4%) |
| Complete HTTP wall time | 1,044.954 ms | 1,059.062 ms |

The photo preparation included a 1.055 ms read and 8.045 ms hash over
10,321,920 embedding bytes. The document included a 1.235 ms read and
7.864 ms hash over 10,117,120 bytes. Native text and image-prefill timings
sum to 836.317 ms on the photo and 817.160 ms on the document, matching
the API's reported prompt work of 836.5 and 817.3 ms within timer
rounding. The table therefore reconciles complete wall time without
assigning the remaining sidecar and Python time to a stage it has not
measured. Prefill timings are host wall time around synchronous native
calls; GPU-only time was not measured in this run. The earlier
[GPU profile](../architecture/turing-vision-fast-path.md#remaining-work-in-the-480-row-path)
attributes the kernel groups separately under CUPTI overhead.

The three text calls were 20, 3 and 6 tokens on the photo, and 21, 3 and
6 on the document. Source inspection ties the last split to the media and
turn checkpoints in `Request::read_prompt`. Disabling prompt caching with
the existing `--prompt-cache 0` flag merged the last two calls into one
9-token call. The same instrumented engine and requests gave:

| Request | Cache on | Cache off | Prompt work, on / off | Answer |
| --- | ---: | ---: | ---: | --- |
| Photo | 1.044954 s | 0.992868 s | 836.5 / 785.6 ms | Byte-identical |
| Document | 1.059062 s | 1.010853 s | 817.3 / 770.8 ms | Byte-identical |

This baseline-then-candidate screen saved 52.086 ms (4.98%) and
48.209 ms (4.55%) of complete wall time. Both runs used the 250 W limit;
post-run SM clocks were 1,620 MHz and temperatures 36.12 and 36.81 C.
The image-prefill calls changed by under 4 ms. This is one pass, so it is
a lead for an implementation, not a default speed claim. Cache-off
forfeits image and conversation checkpoint reuse on follow-up requests.

The private 20-entry baseline archive has SHA-256
`5d75bc23e439cbb6635b0e905656fc931d6283c7c7a627832461b2c54204edff`;
the 20-entry cache-off archive has SHA-256
`0915e3f6a0934c78f208be266993eb65f0560b3124fbf99aa2d9d19fcc181d87`.
Both include input images, requests, responses, timings, logs, source and
hash manifests. The temporary servers and probe binary were removed.
The isolated engine rebuilt to its previous SHA-256
`121f8bf90472855cf5e11053870b664a576c10cd995fc1da398763b7fc543e54`;
the resident API returned HTTP 200.

## Media-only checkpoint prototype

A private one-line prototype kept the media checkpoint and skipped the
later turn checkpoint when the current request could create a media
checkpoint. The first photo took 0.991772 s with 786.1 ms of reported
prompt work; the document took 1.016027 s with 770.9 ms. Both answers
matched the cache-on baseline, and the post-image text was one 9-token
prefill call. These times are close to the cache-off screen above, in
one process at the same 250 W limit.

A photo request after the document reused no engine prompt tokens and
took 0.904680 s. The next, consecutive request for the same photo reused
524 tokens, including its 504 image rows, and took 0.279045 s. This
confirms that the media checkpoint can retain image reuse, while the
intervening independent request displaced the live prompt path. The
reused request still split its remaining text into 3- and 6-token calls:
the prototype suppressed the turn checkpoint only when it created a new
media checkpoint. An implementation should also cover an image request
that resumes from an existing media checkpoint.

The private 23-entry archive has SHA-256
`7724fb746460d89ffac4f7d82571996b034bc0ba7fa65d6a20c6d23b3dd1afd4`.
The temporary server was removed. The isolated engine and source were
restored to their pre-prototype hashes, and the resident API returned 200.

## Off-by-default setting

`--image-media-only-checkpoint` now applies the policy only when the
request can create an image-boundary checkpoint or has already resumed
past its image rows. The normal serving path stays selected without the
flag. This also merges the remaining text when a repeated image resumes
from an existing media checkpoint, which the first prototype missed.

One loaded RTX 8000 process used the same pack, guarded FP16 sidecar,
4,096 context, 512 image-token cap, FP16 K/V cache, one running request,
temperature zero and seed 42. A warm-up preceded the photo, document,
photo again twice and 64-token text control. The power limit was 250 W;
the post-run SM clock was 1,620 MHz and temperature 38.81 C. Every
request returned 200, and all answers matched the saved cache-on run.

| Request | Complete wall | Prompt work | Reused tokens |
| --- | ---: | ---: | ---: |
| First photo | 0.992023 s | 786.1 ms | 0 |
| Document | 1.007773 s | 772.5 ms | 0 |
| Photo after document | 0.904112 s | 774.2 ms | 0 |
| Consecutive photo repeat | 0.220337 s | 92.9 ms | 524 |
| 64-token text control | 2.334600 s | 130.1 ms | 0 |

The consecutive repeat reused all 504 image rows and shortened reported
prompt work by 55.1 ms against the earlier prototype's 148 ms. Its
answer and three generated tokens were identical. The text control
generated the same 64 tokens as the prior ABBA run; its complete wall time
was within that run's spread. These are short one-process checks. They do
not establish an ABBA speed claim or cover other image layouts.

The candidate engine SHA-256 is
`871d4d42f1fa7a034de2ac2f98f26ee5a7adee96b6353c1dc5b1b9b558447eda`.
The private 26-entry archive has SHA-256
`e5dd5e48adb0b5711c455e2e89c1c71aee8cf866d31d3e821268db20e824a26b`.
It includes the exact requests, inputs, responses, GPU samples, logs and
candidate source. The temporary server and duplicate binary were removed;
the resident API returned 200.

## Two-image and multi-turn screen

The exact option build then served the same short sequence with the setting
off and on in separate loaded processes: warm-up, two images, an immediate
repeat of those images, and a conversation containing an earlier photo and
a follow-up user turn. Both processes used the 250 W RTX 8000, the same
native pack and guarded FP16 sidecar. All eight requests returned 200;
each option-on answer matched its option-off answer byte-for-byte.

| Request | Option off, complete wall | Option on, complete wall | Prompt work, off / on | Cached tokens, off / on |
| --- | ---: | ---: | ---: | ---: |
| Two images | 3.206360 s | 3.144194 s | 1551.3 / 1503.2 ms | 0 / 0 |
| Immediate two-image repeat | 1.534413 s | 1.532828 s | 97.8 / 94.8 ms | 1038 / 1035 |
| Photo in an earlier turn | 1.066273 s | 1.013570 s | 869.4 / 814.8 ms | 0 / 0 |

The option retains a checkpoint after both images. On the repeat it
reused 1,035 of 1,045 prompt tokens, three fewer than the ordinary turn
checkpoint, while complete wall time was about the same. The first
two-image request showed 48.1 ms less reported prompt work, and the
multi-turn request 54.6 ms less. These are one-pass observations, not
matched performance claims. The two-image reply used all 40 allowed
output tokens and stopped before naming the exchange; its byte-identical
truncation checks parity but cannot establish full two-image accuracy.

Both post-run SM clock samples were 1,620 MHz, with GPU temperatures
38.53 and 38.88 C. Option-off model load took 16.4 s; option-on took
42.1 s, unusually slow despite the same 14.0 GiB GPU placement. The
cause is unknown, and startup is excluded from the request comparison.
The private 34-entry archive has SHA-256
`be033859e46bc9f8964a32c22831606e26c3b9751eff76e7003d83828202365e`.
It includes both configurations, input bytes, responses, raw logs, source
and hashes. Both temporary containers were removed, and the resident API
returned 200.

## Completed two-image and mixed-answer screen

One further baseline-then-candidate pass used the exact option build with
the setting off and on. Each loaded process served the same warm-up and
four uncached requests: a two-image prompt requiring a short answer, pinned
TextVQA row 24, pinned DocVQA row 10, and the earlier photo follow-up
conversation. All ten requests returned 200. The option-on answers were
byte-identical to option-off, with the same output-token counts and stop
reasons. The two-image reply completed in eight tokens as
`Dakota Digital; LSE`, naming both images correctly.

| Request | Complete wall, off / on | Prompt work, off / on | Output tokens |
| --- | ---: | ---: | ---: |
| Two images | 2.044743 / 2.005422 s | 1533.1 / 1490.5 ms | 8 |
| TextVQA 24 | 0.991263 / 0.950340 s | 826.9 / 783.8 ms | 2 |
| DocVQA 10 | 1.474079 / 1.428857 s | 976.8 / 929.9 ms | 11 |
| Photo follow-up | 1.066668 / 1.008208 s | 869.1 / 811.0 ms | 5 |

The DocVQA row 10 answer remained incorrect under exact match in both
settings; this is a checkpoint-parity screen, not an accuracy gain. Every
request reported zero cached tokens. Reported generation times differed by
at most 0.3 ms between settings. Prompt work fell by 42.6 to 58.1 ms in
this pass, but run order and sample size prevent a broad speed claim.
Both runs used a 250 W limit, 1,620 MHz post-run SM clock and 36,057 MiB
post-run GPU allocation; post-run temperatures were 38.59 and 38.88 C.
Model load took 16.2 and 16.3 s.

The private 41-entry archive has SHA-256
`68658d76ac05bac6c760749c6b68e0f35931180e3ee22116ede31222c9dc3b39`.
It retains both configurations, pinned image bytes, requests, responses,
GPU samples, logs, candidate source and file hashes. Both temporary
containers were removed, and the resident API returned 200.

## Matched photo timing

One fresh-process A/B/B/A run compared the exact option build with the
setting off (A) and on (B). Each process served the same warm-up image,
then uncached TextVQA row 24. The photo answer was ` warning` in all four
runs, with 530 prompt tokens, two output tokens, no cache reuse and a
`stop` finish. The 250 W limit and post-request 1,620 MHz SM clock held
throughout.

| Run order | Photo wall | Prompt work | Generation |
| --- | ---: | ---: | ---: |
| A1 | 1.008478 s | 840.2 ms | 34.5 ms |
| B1 | 0.974153 s | 798.3 ms | 34.5 ms |
| B2 | 0.967464 s | 795.8 ms | 34.5 ms |
| A2 | 1.007802 s | 839.8 ms | 34.5 ms |

The paired mean fell by 37.3 ms (3.7%) in complete wall time and 43.0 ms
in reported prompt work. The observed photo gain was 34.3 to 40.3 ms
across the two baseline/candidate positions. The option-on warm-ups
waited about ten seconds for model loading, so they are excluded from
this warmed-photo comparison. Post-request GPU temperatures ranged from
35.72 to 36.38 C, with 36,055 MiB allocated in each leg.

The private 36-entry archive has SHA-256
`82e261332108da01e492dacc02689c913ac47b209ab162f1f83578d4d1270dc6`.
It includes the exact inputs, configurations, responses, raw logs, GPU
samples, candidate source and hashes. All four temporary containers were
removed. The installed API returned 200, and the 53 MB test binary copy
was removed after the archive was made. This run supports a gain on this
one photo; it does not qualify a default across image contents.

## Frozen photo and document screen

The exact option build served 30 frozen image requests with the setting
off, then the same order with it on: nine TextVQA photos and 21 DocVQA
documents. It omitted TextVQA row 24 and DocVQA rows 00, 03 and 10
from the recent small screens. All 60 requests returned 200. Every
paired answer was byte-identical, with matching prompt and output token
counts and stop reasons. Each request reported zero cached tokens. Reported
generation times differed by at most 0.6 ms.

| Selection | Count | Mean complete wall, off / on | Mean prompt work, off / on |
| --- | ---: | ---: | ---: |
| TextVQA photos | 9 | 1.032750 / 0.987494 s | 822.8 / 778.0 ms |
| DocVQA documents | 21 | 1.204427 / 1.158050 s | 859.9 / 814.6 ms |

Complete wall time fell on every case by 37.2 to 55.1 ms in this fixed
off-then-on pass. Run order makes these timings diagnostic; the matched
photo A/B/B/A above remains the controlled speed evidence. Both runs
used a 250 W limit, 1,620 MHz post-run SM clock and 36,055 MiB post-run
GPU allocation. Post-run temperatures were 44.78 and 45.62 C. The
warm-up requests overlapped model loading and are excluded from the
table.

The frozen selection SHA-256 is
`c880bb39e134aecc7b8ee696f2a6dc7e1a2e3f2c7e1bbb20826e851b3113c941`.
The private 147-entry archive has SHA-256
`1fb4e3da77884d3e3b7269ae056a4dc01ba55fb8051cc73a28969cb6470aaf8d`.
It includes the selected image bytes, manifests, requests, responses,
configurations, logs, GPU samples, candidate source and file hashes.
Both temporary containers and the test binary copy were removed; the
installed API returned 200.

## Answer-token probability check

One photo and one document from the frozen selection were requested with
`logprobs: true` and `top_logprobs: 20`, first with the option off and then
on. Both answers, token counts and stop reasons matched. The returned
log-probability arrays were exactly equal at API precision: two reported
photo positions and 12 document positions, with 20 alternatives each.
The API omits stop tokens from these arrays, so this checks 14 of the 16
generated tokens and does not compare the full vocabulary distribution.

| Request | Complete wall, off / on | Prompt work, off / on |
| --- | ---: | ---: |
| Photo | 1.047017 / 0.994550 s | 838.6 / 787.8 ms |
| Document | 1.393577 / 1.344388 s | 816.6 / 773.8 ms |

These are fixed-order diagnostic times at 250 W, not an ABBA result.
Post-run SM clocks were 1,620 MHz, temperatures 37.19 and 37.84 C,
and GPU allocation 36,057 MiB. The private 30-entry archive has SHA-256
`e135ec1391b1251403f14761d9b243cd6c81311d5e9cbf274dcb56e2137c8832`.
Both temporary containers and the test binary copy were removed; the
installed API returned 200. The standard quality suite refuses image
requests, so its text KLD gate cannot measure this checkpoint policy.

The [two-slot screen](turing-vision-concurrency.md#pooled-state-isolation-and-repair)
traced the overlapping answer change to pooled recurrent state. With that
fix, a [short media-only overlap](turing-vision-stage-map.md#pooled-fix-overlap-with-media-only-checkpoints)
returned the full document and photo answers. Keep the option off by
default until wider pooled concurrency and platform checks pass. The
frozen answer screen need not be repeated. Owner agent: qualify more
overlap orders. Owner TBD: Windows, Blackwell and equal-precision
llama.cpp qualification.

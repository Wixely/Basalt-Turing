# Fused prompt vision quality check

Measured 2026-12-12 on one Quadro RTX 8000 at 250 W. The fused
engine from `8b789d189` had SHA-256
`0d6f638876eb6eaa882bf73673eb419f9708f8db0cd98763ce01dd58c6b81739`.
It used the FP16 image sidecar SHA-256
`de5562e345329189a9f3422866ccb63e2ef426aad1435ead4ba7b019306775de`
and the native Qwen3.8-27B NVFP4 pack. The private configuration used
4096 context, FP16 K/V, one request, no drafting, GPU vision, a
512-image-token cap and media-only checkpoints. The installed text API
remained resident.

## Thirty documents

The fixed DocVQA validation sample uses 30 evenly spaced rows from the
pinned dataset revision `1793c0ae6e2858b2d41834558dac59b35d507d17`.
After one excluded image warm-up, the fused build served all 30 requests
in order. All returned HTTP 200 with zero prompt reuse. Its answers,
prompt-token counts and generated-token counts matched the saved
no-drafting FP16-sidecar reference on every row.

Both builds scored 25/30 by case-insensitive exact match against any
published answer after trimming whitespace. The fused run averaged
1.108 s of complete HTTP wall time, spanning 0.919 to 1.426 s. This
single-process figure is a quality and operating check, not an ABBA
speed claim. Together with the earlier ten-answer TextVQA identity
check, the fusion has no observed answer regression on these 40 fixed
images. These samples do not establish quality across all documents,
charts, photographs or image sizes.

## Service boundary

The same loaded process served document row 0 again with the same
answer and zero cached tokens. An empty-message request then returned
HTTP 400 in 6 ms. Repeating row 0 afterward returned the same answer
with 515 cached prompt tokens in 228 ms. GPU allocation was 40,135 MiB
before and after those three requests. Stopping the temporary container
released its allocation, leaving the installed text API at 17,625 MiB
and HTTP 200. No candidate container remained.

The excluded warm-up took 12.48 s. `/health` can return HTTP 200 while
`loaded` is false, and weight loading finished just before this image
response. The preceding comparison's 48.81-second client span also
overlapped weight loading. These timings do not establish an image
first-use regression.

The private evidence archive has SHA-256
`bab3660127dae6d6a6030506c3d4734eda3868b592e06af9f6798697c4117567`.
It retains the 30 image and request bytes, published answers, baseline
and candidate responses, timings, configuration, commands, engine logs,
GPU samples and hashes. The temporary source copy was removed after
the archive was verified.

## Cancellation and restart

A separate check waited for `/health` to report `loaded: true`. It first
served document row 0 with the saved answer. The client then left a
different image request after 0.301 s; curl exited 28 and the engine
logged the turn as cancelled with no generated tokens. A following
document returned HTTP 200 with the saved answer and token counts.
GPU allocation remained 40,135 MiB across the cancelled and recovery
turns. The temporary container stopped and auto-removed, returning
GPU allocation to the installed text API's 17,625 MiB baseline.

The same binary then started in a new container. After `loaded: true`,
it served row 0 again with the saved answer, stopped, and returned GPU
allocation to baseline. The installed text API returned HTTP 200 after
both stops. The private service evidence archive has SHA-256
`3bae826cbb160dafb575c8a245ed76734e0e485bc38f6041bcbeae69c8a76ea5`.
It retains health states, exact requests and responses, timings,
engine logs, memory samples, binary hashes and commands.

## BF16 arithmetic check

The same fused engine ran with the saved BF16 image sidecar SHA-256
`a7d78bdf4acbfe4aecc7c3528ed1cd8dafe12b67df7bcc32901bc40c52b645b2`.
It served the fixed ten TextVQA and 30 DocVQA requests after an excluded
warm-up. All 40 returned HTTP 200 with zero prompt reuse. The native pack,
image bytes, configuration and fused engine matched the FP16 check above.

TextVQA answers matched the saved FP16 outputs on 9/10 rows. Row 24
changed only the capitalization of “warning”; both scored 8/10. DocVQA
answers matched on 28/30 rows. Row 7 gained a leading space; row 10
changed between two incorrect answers. Both scored 25/30 after trimming
and case folding. Prompt-token counts matched on all 40 rows, and
completion-token counts matched on 39/40. The BF16 check therefore shows
no score difference on these samples, but it does not establish general
quality parity.

BF16 mean HTTP wall time was 1.118 s for TextVQA and 1.305 s for DocVQA.
The saved FP16 runs averaged 0.935 s and 1.108 s respectively. FP16 was
about 16% and 15% quicker in these separate-process screens. Request
order differed, so these figures are directional rather than a paired
speed result. Active BF16 allocation was 40,119 MiB. After stopping the
auto-removed container it returned to the installed text API's 17,625
MiB; that API remained healthy. The private evidence archive SHA-256 is
`14d74ccdf02db1531ab7dc8a461dc4c92b4505f44fd7fe41239887b564941156`.
It retains requests, images, references, responses, timings, configuration,
logs, memory samples and hashes.

## Short paired precision check

Four fresh processes alternated FP16/BF16/BF16/FP16 with the same fused
engine, native pack, configuration and image bytes. Each waited for
`loaded: true`, served one excluded warm image, then the same photo and
document. All eight measured requests returned HTTP 200 with zero prompt
reuse. Answers and prompt/completion counts matched byte for byte.

| Complete HTTP wall time | FP16 runs | BF16 runs | FP16 mean reduction |
| --- | ---: | ---: | ---: |
| Photo | 0.958, 0.963 s | 1.133, 1.134 s | 15.3% |
| Document | 1.293, 1.294 s | 1.479, 1.480 s | 12.6% |
| Equal-image mean | 1.127 s | 1.307 s | 13.8% |

The power limit was 250 W. Active SM clocks were 1620 MHz and sampled
GPU temperatures stayed below 39 C. FP16/BF16 active allocation was
40,135/40,119 MiB. Every container stopped and auto-removed; GPU memory
returned to 17,625 MiB after each, with the installed text API healthy.
The private evidence archive SHA-256 is
`bc022ee8666d974d05f1b064e98bc440c93618f4ef77c17c3c10b3bec3e4bc43`.
It retains exact inputs and images, responses, timings, configuration,
commands, hashes, logs, health and GPU samples. The two-image check
supports FP16 speed on these requests; the 40-image score screen above
is the available quality evidence.

## High-resolution document check

The final fused engine and FP16 sidecar served the ten previously fixed
large DocVQA pages at a 1024-token image cap. This selection includes
five 512-token misses and five large correct pages, so its score describes
a difficult diagnostic slice rather than an unbiased benchmark. The
dataset revision and image hashes match the earlier document checks.
Only the image cap changed from the fused 512-token configuration.

| Published-answer exact matches | Fused 512 tokens | Fused 1024 tokens |
| --- | ---: | ---: |
| Ten selected documents | 5/10 | 9/10 |

Rows 1, 4, 10 and 21 became correct at 1024 tokens. No previously
correct answer regressed. The 1024-token answers also matched the earlier
MTP run's 9/10 score on this selection. All ten requests returned HTTP
200 with zero prompt reuse after an excluded warm-up. Mean complete wall
time was 1.571 s (range 1.452 to 1.738 s). The saved 512-token responses
came from a separate process, so this check does not measure a paired
speed cost for the higher cap.

The 250 W RTX 8000 allocated 40,275 MiB with the candidate active and
returned to 17,625 MiB after its container stopped and auto-removed.
The installed text API remained healthy. The private evidence archive
SHA-256 is
`7215885e9ece8213d7886ee9f16d5bff91ce5bba6e6c7d1ade6a795e573449e6`.
It retains the frozen selection, exact images and requests, published
answers, current and saved responses, per-case score, configuration,
commands, logs, wall times, GPU samples and binary hashes.

The [loopback opt-in](../architecture/turing-vision-opt-in.md) offers
both caps through one lazy service. The later
[precision decision](turing-vision-default.md) selects FP16 for clean
sm_75 builds. Next action, owner agent: profile the warmed image path. Owner TBD:
concurrency, Windows and Blackwell runtime checks.

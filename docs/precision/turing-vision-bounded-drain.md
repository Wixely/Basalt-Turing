# Bounded decode turn before image prefill

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

A short two-slot screen reduced the reverse-order document stall by giving
ready decode windows a 500 ms turn before an arriving image block enters
prefill. The setting remains opt-in. It runs the existing batch-window
scheduler until the active request finishes or the time budget expires;
the image prefill call and model kernels are unchanged.

Both builds used the same Qwen3.8-27B native pack, guarded FP16 image
sidecar, 512 image tokens, context 4096, FP16 K/V, two slots, no drafting,
media-only checkpoints and a 250 W RTX 8000 limit. Each fresh process
served one excluded warm-up. The second request began 0.4 s after the
first. The control yielded one decode window before image prefill. The
candidate used the bounded turn.

| Arrival order and build | First HTTP wall | Second HTTP wall | Largest decode gap |
| --- | ---: | ---: | ---: |
| Document, photo; one-window control | 2.238 s | 1.557 s | 762 ms |
| Document, photo; bounded turn | 1.506 s | 1.896 s | 122 ms |
| Photo, document; bounded turn | 1.131 s | 1.862 s | 122 ms |
| Photo, document; one-window control | 1.126 s | 1.858 s | 119 ms |

For document-first arrival, the bounded turn shortened the document by
731 ms and delayed the photo by 338 ms. The slower response in that pair
fell by 342 ms. Its document generation timer fell from 1273.0 to
540.3 ms; the photo prompt timer rose from 797.9 to 1145.3 ms. This
matches the intended transfer of time from the running decoder to the
arriving image. Photo-first timings differed by under 5 ms between builds.

All eight timed requests returned HTTP 200 with the same complete photo
and document answers, generated-token counts and zero cached prompt
tokens. The control's document-first gap was attributed to 723 ms of
command work; the candidate had no gap above 122 ms. The 500 ms budget
is checked between windows, so one unusually long window can exceed it.
This first screen did not cover longer answers.

The candidate and control binary SHA-256 values were
`3e92b5b2c500aa020b2f38a13cbdfa543ed091052da470a5f6c8ad2364cdf607`
and `e55e68b0e578c4ad1bcb8cceaa29bb25e599ea22b382b307d997e5f7f50aba4a`.
The private 58 KiB evidence archive has SHA-256
`461eb8dfc362a9b545f948034cc6b8957443a7054a9d2124bd12da9eb5059f40`.
It retains the source patch, configuration, input hashes, build logs,
responses, timings and engine logs. These are one-process screens, run
candidate then control in each arrival order. The test source and binary
were restored, temporary containers and binary backups were removed,
and the installed text API returned HTTP 200.

## Longer answer and client disconnect

One fresh process ran the same opt-in candidate and guarded FP16 sidecar.
After a separate warm-up, a text request started first and a photo arrived
0.4 s later. The text request generated all 160 allowed tokens in 6.616 s;
the photo returned ` Dakota Digital` in 1.647 s. Both reported zero cached
tokens. The photo's 1292.9 ms prompt timer includes time while the text
decoder had its bounded turn. The decoder then had a 770 ms command gap
during image prefill, resumed, and finished with `length` termination.
The longer reply confirms that the image is admitted after the bounded
turn even while another request continues.

A second long text request streamed beside a document image. Its client
timed out after 2.401 s, having received 8782 bytes. The engine logged
`end=cancelled` after 40 generated tokens. The document returned the full
13-token answer in 2.024 s with zero cached tokens. A following short
request returned `OK` with HTTP 200 in 0.205 s. The server remained
healthy. This checks one disconnect timing, not every cancellation phase.

The private response, stream, configuration and log archive has SHA-256
`0d08491729ea44d7fd70e08999b0b36262561f380537fa34049126ccc15939da`.
The candidate binary matched the earlier short screen. Its source and
binary were restored, the temporary container and binary backup were
removed, and the installed text API returned HTTP 200.

## Why the earlier paced image read still stalled

The [paced image experiment](turing-vision-stage-map.md#paced-image-prefill-screen)
kept the 504-row image grid in one model call and launched two layers at a
time on a low-priority stream. Its reverse-order decode gap remained 762 ms.
The saved source patch used the ordinary beside-read credit of 2,048 prompt
rows per decode turn. Since the entire image contains fewer rows than that
credit, its layer slices could all be admitted before the scheduler required
another decode turn. The saved trace records no batch window during the
image-prefill interval. This explains why pacing did not bound the gap,
although the trace does not isolate GPU scheduling within the call.

Reducing admission credit leaves the 504-row fast matrix products intact.
Splitting the rows into roughly equal chunks would cross the fast product's
480-row cutoff. The 384-row down product was 9.7% slower than MMQ in the
[operation screen](turing-vision-prompt-480.md#real-shape-operation-screen).

## Image-only credit screen

An opt-in test used the existing paced prompt stream with 128 rows of
image credit per decode turn. The image stayed in one 504-row model call.
Ordinary text prompt reads kept their 2,048-row budget. One RTX 8000 at
250 W served the same native pack and installed image sidecar in every
process. Each process warmed the sidecar with one excluded image, then
started a 160-token text reply and sent the same photo 0.4 seconds later.
Context was 4,096, K/V FP16, two slots, 512 image tokens, no drafting,
media-only checkpoints and the bounded decode turn. Only the image-beside
setting changed. The same executable served all four processes in
control, candidate, candidate, control order.

| Process | Text HTTP wall | Photo HTTP wall | Largest text decode gap |
| --- | ---: | ---: | ---: |
| Control A1 | 6.878 s | 2.047 s | 770.3 ms |
| Candidate B1 | 6.841 s | 2.146 s | 189.8 ms |
| Candidate B2 | 6.817 s | 2.127 s | 189.7 ms |
| Control A2 | 6.851 s | 2.019 s | 769.1 ms |

The paired means reduce the largest gap by 580 ms, or 75.3%. The text
reply finishes 36 ms sooner; the photo finishes 104 ms later. All eight
answers, prompt and generated-token counts, finish reasons and zero-cache
reports match between settings. A separate document-first pair did not
reproduce the image stall and is excluded from this table. The long-text
pair keeps a decoder active through image prefill.

One further candidate process streamed a long text reply while a document
arrived. The client timed out after 2.4 seconds with 8,114 bytes received;
the engine cancelled its slot after 35 tokens. The document returned its
full 13-token answer in 2.489 seconds, and a following `OK` request
returned HTTP 200 in 0.188 seconds. Its largest decode gap was 187.6 ms.
This checks one disconnect timing.

The candidate executable SHA-256 was
`191a6754fbdd69199a8e9b9d9a94ee6c6680b25f35ff6a521f992037090ef484`;
the installed sidecar SHA-256 was
`a7d78bdf4acbfe4aecc7c3528ed1cd8dafe12b67df7bcc32901bc40c52b645b2`.
The private 12 KiB archive contains the source patch, build logs,
configurations, input hashes, responses, timings and server logs. Its
SHA-256 is `8e182bb4c1aac11ffca9b0476aae9ff3eca48caa173256e7c15dbaa68c687420`.
The test source and binary were restored, the added sidecar and temporary
binaries removed, and the installed text API returned HTTP 200. No test
containers remain.

## Larger credit screen

One fresh process changed only the image credit from 128 to 256 rows.
It used the same warm-up, long text and photo requests at 250 W. The
text reply took 6.840 seconds, the photo took 2.108 seconds, and the
largest decode gap was 347.8 ms. Both answers, token counts, finish
reasons and zero-cache reports matched the 128-row runs. The photo was
about 29 ms faster than the 128-row mean, close to the 19 ms spread of
that pair, while its decode gap grew by 158 ms. This single process is
a tradeoff screen, not an ABBA comparison; it does not support changing
the experimental 128-row budget.

The 256-row executable SHA-256 was
`d2f22515fc4e6587886f7c5014b876291812e2cca17b991ac41440034741abf5`.
Its private source-difference, build, response and log archive has
SHA-256 `156efcb290c1a3645a34c54c12f3ded0c26ea632da67d1da4cf25cfe01b045a2`.
The source and executable were restored, the temporary sidecar removed,
and the installed text API returned HTTP 200. No test container remains.

## Two-image overlap

A long photo description followed by a document image tested the paced
path with vision requests in both slots. The document arrived 1.4 seconds
after the photo started, while its 128-token answer was still decoding.
All four fresh processes used the same executable and installed sidecar
as the 128-row screen, one excluded warm-up, context 4,096, FP16 K/V,
two slots, a 512-token image cap, no drafting, media-only checkpoints
and a 250 W limit. Only the image-beside setting changed in control,
candidate, candidate, control order.

| Process | Long photo HTTP wall | Document HTTP wall | Largest photo decode gap |
| --- | ---: | ---: | ---: |
| Control A1 | 6.715 s | 2.429 s | 758.1 ms |
| Candidate B1 | 6.682 s | 2.541 s | 185.4 ms |
| Candidate B2 | 6.684 s | 2.536 s | 185.6 ms |
| Control A2 | 6.722 s | 2.443 s | 760.5 ms |

The paired means shorten the largest gap by 574 ms, or 75.6%. The long
photo finishes 36 ms sooner; the arriving document finishes 103 ms
later. All eight timed answers match byte for byte, including the full
document phrase. Prompt and generated-token counts, finish reasons and
zero-cache reports also match. One candidate process took 52.7 seconds
to load model weights against about 15 seconds for the other three.
That first-use delay is excluded from the request timings; its cause
is unisolated.

The private 12 KiB archive contains the source patch, build log,
configurations, exact requests and hashes, all responses, timings and
server logs. Its SHA-256 is
`e6ef66b6b956fba83b876fda6dec81c98018ba9e730547d15f4b5ec602df18c2`.
The test source and binary were restored, the added sidecar was removed,
all test containers exited, and the installed text API returned HTTP 200.

Next action, owner agent: check answer identity across a wider image
selection under overlap, then decide whether the responsiveness gain and
document delay justify a default. Owner TBD: Windows and Blackwell
runtime qualification.

## Varied image overlap

Three TextVQA photos and three DocVQA documents exercised the 128-row
path in separate control and candidate processes. Each photo asked for
a long description with a 128-token cap; a document question arrived
1.4 seconds later. Each process warmed on a separate image once, then
served all three pairs in the same order. The executable and sidecar
matched the two-image test above. The RTX 8000 limit was 250 W, with
context 4,096, FP16 K/V, two slots, no drafting, 512 image tokens and
media-only checkpoints. Only the image-beside setting changed.

| Photo / document | Control photo / document HTTP wall | Candidate photo / document HTTP wall | Largest photo decode gap, control / candidate |
| --- | ---: | ---: | ---: |
| 0 / 00 | 6.728 / 2.063 s | 6.663 / 2.171 s | 759 / 185 ms |
| 5 / 10 | 6.792 / 2.757 s | 6.773 / 2.877 s | 885 / 251 ms |
| 16 / 26 | 6.804 / 2.245 s | 6.796 / 2.331 s | 920 / 250 ms |

All six answers match byte for byte between settings, with the same
prompt and generated-token counts, finish reasons and zero cached tokens.
Across these pairs, the largest decode gap averages 855 ms in control
and 229 ms with pacing. The long photo averages 31 ms faster, while the
arriving document averages 105 ms slower. A following text request
returned `OK` in 0.208 seconds. This is one process per setting and
does not establish an ABBA latency gain. The existing published-answer
scores were not recalculated for these concurrent requests.

The private 1.5 MiB archive contains the six image bytes, exact requests,
source patch, binary and image hashes, build log, responses, timings,
configurations and server logs. Its SHA-256 is
`15d7bb7eb40ee3171563fd6e075b446efc8987a800e7ffc6cf4499e9a7cd313e`.
The source and executable were restored, the added sidecar was removed,
all test containers exited, and the installed text API returned HTTP 200.

Next action, owner agent: decide whether the measured decode-gap reduction
and arriving-image delay warrant an opt-in deployment or a default on
Turing. If changing the default, repeat a compact mirrored comparison
and the selected quality check. Owner TBD: Windows and Blackwell runtime
qualification.

## Clean-runtime overlap check

Measured 2026-12-11 at 250 W. A clean rebuild from current source fixed
stale generated flags and a stale parser object in the private vision
runtime. The resulting engine has SHA-256
`fc22591430cc5ae747d2a39e6fb87388641fe49549989ce444dbca45e32c44a9`.
The guarded FP16 sidecar is unchanged. With the installed text API
resident, each fresh process warmed on the same document, started a
160-token text reply, then received the same photo 0.4 seconds later.
The two checks below use that same engine; only image-beside pacing
changes. They are one process per setting, so small wall-time differences
remain directional.

| Setting | Text HTTP wall | Photo HTTP wall | Largest text decode gap |
| --- | ---: | ---: | ---: |
| Pacing off | 6.604 s | 1.073 s | 836.6 ms |
| Image beside text | 6.596 s | 1.194 s | 262.2 ms |

Both settings returned the same text and photo answers, token counts,
finish reasons and zero-cache reports. The photo's reported prompt work
rose from 752.2 to 854.6 ms. A separate yield-window-plus-beside screen
took 1.725 s for the photo, making it a poor choice for this service.
The existing on-demand setting stays off: image-beside pacing improves
text-stream responsiveness during overlap but delays the arriving image
in this check. A stronger case for enabling it would need a compact
mirrored timing run and a stated priority for stream gaps over image
completion.

The private 42-entry archive contains the configurations, exact requests,
build and source identities, responses, timings and server logs. Its
SHA-256 is `0541571aa92c79ca2280149060ef573b0e41a8b189aa0b069cd8c0e85954e66c`.
Every test container exited; the installed text API returned HTTP 200
and free GPU memory returned to 27,746 MiB. Next action, owner agent:
target image prompt computation without imposing this overlap delay.

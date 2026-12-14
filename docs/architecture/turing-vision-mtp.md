# Turing image answers with MTP

Measured 2026-12-11 on Qwen3.8-27B and one RTX 8000 at 250 W. The dense
prompt path already gives the MTP layer image embeddings and their
three-axis positions. Turing's model-admission check had refused vision
with drafting. The change allows FP16 vision with the existing MTP widths;
the FP16 image encoder, main-model products and Blackwell path are unchanged.

Four fresh processes alternated plain vision, MTP, MTP and plain vision.
Each served one excluded document warm-up, then the same camera question
and a 160-token image description. The image bytes, prompts, output limits,
image budget, context, FP16 K/V and resident text API were fixed. There was
no prompt reuse. All 12 requests returned HTTP 200. Every answer and token
count matched across the four processes, including the 160-token description.

| Complete HTTP wall | Plain A1 | MTP B1 | MTP B2 | Plain A2 |
| --- | ---: | ---: | ---: | ---: |
| Three-token camera answer, seconds | 0.962732 | 0.962771 | 0.965557 | 0.957901 |
| 160-token description, seconds | 6.333809 | 4.204742 | 4.182914 | 6.329144 |

The description means are 6.331477 and 4.193828 seconds: MTP uses
33.76% less complete-response time. Its reported generation work falls
from about 5.508 to 3.348 seconds, with 99 of 118 drafts accepted in each
MTP process. The short answer is effectively tied. MTP raises reported
prompt work by about 15 ms for the description and GPU use by 466 MiB;
4,360 MiB remained free beside the text API.

The first MTP warm-up took 32.3 seconds, while its second took 11.5;
the two plain warm-ups took 10.2 and 11.5 seconds. A later MTP warm-up
took 38.8 seconds. These excluded requests include model loading, which
showed slow reads in the server log. Cold-start spread remains unexplained
and should be measured separately before a service-startup claim.

One MTP process then answered the frozen ten scene-text images and 30
documents. The scene-text diagnostic remains 8/10. All 30 document answers
match the current clean plain-vision run byte for byte, retaining 25/30
case-insensitive exact matches. Each of the 40 requests returned HTTP 200
with zero cached prompt tokens. A repeated camera request retained its
answer, and a five-image request matched the saved plain-vision answer.
The two-slot repeat reported zero prompt reuse. A later one-slot check
below exercised checkpoint restoration.

The candidate engine SHA-256 is
`d82d6c72cd111b909761f64515ae0dee602585c25cf9ae5eb8bdf6b150b9d8df`.
The private evidence archive retains the source change, build log, input
checksums, configurations, responses, timings and server logs. Its SHA-256 is
`2bb7858c6f35ed3938eadc78b92b3b91992af6964fc14ef5d2aa2e920db573fe`.
Every temporary container auto-removed and the text API stayed healthy.

## Checkpoint and overlap checks

One MTP process served a warm document, camera photo, another document,
then the camera photo twice. The last photo reused 524 of 534 prompt
tokens and kept the same three-token answer. Its reported prompt work was
94.2 ms and complete wall time 0.231 s; the preceding photo read the
image again in 766.5 ms of prompt work. The previous two-slot repeat used
different slots and had zero reuse with both plain vision and MTP. The
one-slot run verifies the image checkpoint restore path with MTP.

A fresh two-slot process served uncached overlapping pairs, with the
second image arriving 0.4 seconds after the first request. The document
kept its complete 13-token solo answer; it took 2.239 s beside the photo,
versus 1.196 s alone. A 160-token image description then matched its solo
answer byte for byte, with the same 99 accepted drafts out of 117 offered.
It took 5.220 s beside a different photo, versus 4.252 s alone. Both
second photos returned their saved baseline answers. All four overlap
responses returned HTTP 200 with zero prompt reuse. The process remained
healthy with 4,336 MiB GPU memory free after the requests.

These are two request pairs in one process; they do not establish
aggregate throughput or cancellation behavior. The private service-check
archive contains response JSON, wall times, logs and configuration
checksums. Its SHA-256 is
`efa16998181927d362955f89f7466540b1bdfe338b9bd1a44d274f4494050d4a`.
The temporary containers auto-removed, the installed text API returned
HTTP 200 and free GPU memory returned to 27,746 MiB.

## Installed llama.cpp MTP spot check

The installed llama.cpp build 12977 (`1579b0254`) served one excluded
fine-print warm-up and the same 160-token camera description at 250 W.
Both engines saw 543 prompt tokens, generated 160 tokens, used FP16 K/V,
a 512-token image cap and zero prompt reuse. llama.cpp offered at most two
drafts per window, matching Sandstone's MTP width. It returned HTTP 200
in 4.969424 s, against Sandstone's earlier two-process mean of 4.193828 s.
That is 15.61% less complete-response time for Sandstone on this fixture.
llama.cpp reported 1151.44 ms of prompt work and 3712.80 ms of generation;
Sandstone's two MTP legs averaged about 776.7 and 3348.0 ms. Timer boundaries
differ, so the complete HTTP wall is the main comparison.

Both answers reached the 160-token limit and differed in wording and
detail. The installed models also use Q4_K_M and NVFP4 weights respectively.
One llama.cpp process cannot establish a stable speed lead or equal model
quality. Its warm-up took 44.914 s and is excluded. Docker marked that
container unhealthy while its HTTP health and timed requests succeeded;
the image's health-check mismatch was not investigated. The private
request, response, command and log archive has SHA-256
`4ba4a8820ce937a2db6e76c6dcda904776a768d4bd800af5dd0622f3f49156ff`.
The temporary container auto-removed, the text API returned HTTP 200 and
free GPU memory returned to 27,746 MiB.

## Reverse overlap and cancellation

One fresh MTP process served an excluded warm-up, then began the 160-token
image description before a document request arrived 0.4 seconds later.
Both returned HTTP 200 without prompt reuse. The description matched its
solo answer byte for byte and took 5.845 s, versus 4.252 s alone. The
complete 13-token document answer also matched its solo control and took
2.467 s, versus 1.196 s alone. The description accepted 99 of 120 offered
drafts; its solo control accepted 99 of 117. The scheduling changed, but
the final text did not. This checks one reverse order, not throughput.

A streamed image answer was then cancelled by the client after 2.5 s.
The client received 61 data events and exited on its time limit; the
server logged `end=cancelled` after 62 generated tokens. An uncached photo
request immediately afterward returned its saved answer with HTTP 200 in
0.954 s. The vision process still answered health checks. After it stopped,
the container auto-removed, the installed text API returned HTTP 200 and
free GPU memory returned to 27,746 MiB. The private command, response,
stream, log and checksum archive has SHA-256
`53d70120a19e91aa1ed1c4cba15ae3983be5034bd0900d9e81e3897272332bf4`.

MTP is useful for longer image answers; it offers no measured gain on the
short scene-text question. The [document budget screen](../precision/turing-vision-image-budget.md)
found a higher-quality option with a latency cost. Next action, owner
agent: check held-out documents and assess a request-scoped quality choice
before deciding on a resident vision service. Owner TBD: Windows and
Blackwell runtime checks.

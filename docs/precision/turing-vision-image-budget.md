# Turing 480-token image budget screen

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

Keep the 512-token image cap for the guarded FP16 vision path. On the
same binary and the same 30 DocVQA questions, a 480-token cap scored
24/30 against 25/30 at 512. The smaller cap saved time, but lost one
correct document answer. The cap remains an experiment.

## Configuration and quality

One Quadro RTX 8000 ran at its 250 W limit with the native NVFP4 pack,
FP16 K/V cache, 4096 context, two request slots, no drafting, and
media-only image checkpoints. The candidate binary lowered both Turing
prompt-product thresholds from 480 to 432 rows. Its SHA-256 was
`49955bc9f15e30be1cdd88aaa60079d5015b5539a6fe9d5393b8501a6e0c5e31`.
The frozen validation images and questions are described in the
[earlier budget screen](turing-vision-stage-map.md#image-budget-and-432-row-cutoff-screen).

The first 480-token run accidentally used the installed image sidecar
(`a7d78bdf4acbfe4aecc7c3528ed1cd8dafe12b67df7bcc32901bc40c52b645b2`).
It scored 25/30 against a saved 512-token response set from an earlier
build. That comparison cannot qualify the guarded FP16 path.

The same binary was then tested at both caps with the guarded FP16
sidecar (`7ac047f087f5d8309d2409feba6723ad9139f05130a7f1814f2889b53fc3a805`).
Each cap ran in a fresh process with one text warm-up followed by the
30 fixed document requests. All 60 requests returned HTTP 200 with
zero cached prompt tokens. Case-insensitive exact matching after
trimming and collapsing spaces gave:

| Guarded FP16 sidecar | 512 tokens | 480 tokens |
| --- | ---: | ---: |
| DocVQA diagnostic score | 25/30 | 24/30 |
| Complete HTTP wall, mean of 30 | 1.102310 s | 1.087133 s |

The 480-token answers changed on six documents. One previously correct
answer became incorrect; the other five changes did not affect the
score. These timings are from separate processes in 480/512 order,
so the 15.18 ms difference is a screen rather than paired speed
evidence. The guarded 512-token responses matched the earlier saved
responses on 29 of 30 documents; the remaining answer was incorrect
in both runs.

## Paired timing with the installed sidecar

Before the sidecar mismatch was found, the same binary ran with the
installed sidecar at 512/480/480/512 tokens in A/B/B/A order, one
fresh process per leg. Configurations differed only in
`image-max-tokens`. Each process handled an untimed image warm-up and
three uncached documents (indices 00, 14, and 29). All twelve timed
requests returned HTTP 200 with zero cached tokens and matching answers
across the four legs for each document.

| Complete HTTP wall, mean of three | 512 A1 | 480 B1 | 480 B2 | 512 A2 |
| --- | ---: | ---: | ---: | ---: |
| Seconds | 1.244496 | 1.218131 | 1.219610 | 1.244885 |

The two 512-token legs average 1.244691 s; the two 480-token legs
average 1.218871 s, a 25.82 ms (2.07%) difference. The cap reduced
the three prompt counts by 44, 44, and 19 tokens. This timing applies
to the installed sidecar and does not erase the guarded FP16 quality
loss. Its first-use image warm-up took about 19.5 to 19.9 s per leg
and is excluded from timed results.

The private patch, configurations, requests, image hashes, responses,
timings, build logs, and server logs are in the remote evidence archive
with SHA-256
`a919c3fb423bf17715457c175152cdf4c042804829d747a13378b1f191a449b7`.
The test source and binary were restored to their original hashes. The
temporary containers and duplicate binaries were removed. The installed
text API returned HTTP 200.

## Larger document budget with MTP

Measured 2026-12-11 on the current clean Turing vision build at 250 W.
Before the new run, a ten-document diagnostic was fixed: the five misses
at the 512-token cap plus the five largest correctly answered images by
original pixel area. All ten source images exceed 3.3 megapixels. That
deliberately difficult slice scored 5/10 at 512 tokens and 9/10 at 1024.
The four newly correct answers read a lobbyist name,
president's surname, tobacco-study title and document number. No
previously correct answer became incorrect.

The remaining 20 documents were read once at 1024 tokens. Together the
two fresh processes returned 30 HTTP 200 responses with zero prompt
reuse. Against the saved current-build 512-token MTP answers, the
case-insensitive exact-match score rose from 25/30 to 29/30. The same
four misses were corrected across the full sample; the other 25 correct
answers stayed correct. Twenty-three answers were byte-identical and
three changed only whitespace or capitalization. One abbreviation
question remains incorrect by this exact-match diagnostic. All 30 pinned
image hashes passed verification.

| Frozen 30-document sample | 512 tokens | 1024 tokens |
| --- | ---: | ---: |
| Published-answer matches | 25/30 | 29/30 |
| Mean complete HTTP wall | 1.082 s | 1.601 s |
| Free GPU memory after requests | about 4,348 MiB | 4,180-4,182 MiB |

The higher cap costs about 48% more request time in these separate-process
runs; the wall figures are not a paired speed benchmark. The current
scene-text check found no accuracy gain from 1024 tokens, so the
512-token on-demand profile remains the fast path. A separate inactive
1024-token profile is available for document-quality work. Both processes
auto-removed, the installed text API returned HTTP 200, and free GPU
memory returned to 27,746 MiB.

The engine SHA-256 was
`d82d6c72cd111b909761f64515ae0dee602585c25cf9ae5eb8bdf6b150b9d8df`.
The private 16 KiB archive contains selection, input checksums, all 30
responses at both caps, wall times and server logs. Its SHA-256 is
`89cf42493caf5add6c7f7bfe3b41af49bd3b7ed333d226b0c54a248ea4a4ce98`.
This selected sample does not establish general document accuracy.

The held-out check below tests the document-quality choice beyond this
sample.

## Held-out document check

Measured 2026-12-11 at 250 W. Eight previously unused DocVQA validation
rows were fixed at indices `44 + 669*i`, for `i=0..7`, before either cap
ran. Their IDs do not occur in the earlier 30-document sample. The same
installed MTP vision engine, guarded FP16 sidecar, NVFP4 pack, FP16 K/V,
4096 context and two request slots served both caps. Each process took
one excluded image warm-up, then the eight requests in index order.
All 16 timed responses returned HTTP 200 with zero cached prompt tokens.

| Held-out eight documents | 512 tokens | 1024 tokens |
| --- | ---: | ---: |
| Case-insensitive exact published-answer matches | 6/8 | 7/8 |
| Mean complete HTTP wall | 1.146 s | 1.591 s |
| Free GPU memory after requests | 4,362 MiB | 4,196 MiB |

The higher cap corrected a table-cell answer from an unrelated number to
the published author-year citation. The other seven answers were unchanged
except for leading whitespace. One answer at both caps spells the published
company name without spaces after its initials; this is a punctuation
mismatch under the stated exact-match diagnostic. The separate-process
timing suggests about 39% more complete-request time at 1024 tokens.
It is not an ABBA speed claim. Along with the earlier targeted screen,
this supports the document-quality option, but eight held-out cases do not
establish general DocVQA accuracy.

The private manifest records the pinned dataset revision, selection,
questions, answers, original image sizes and image hashes. The request
and response files, wall times, GPU samples and server logs are in the
private evidence archive, SHA-256
`91ce2575508656b98986a5a9c5cc93632375a9249fdbc22e727e443fec21cb33`.
The temporary containers auto-removed. The text API returned HTTP 200,
and free GPU memory returned to 27,746 MiB.

## Held-out request stages

The saved responses expose engine prompt and generation timers for the
same eight documents. Subtracting them from complete HTTP wall leaves a
residual that includes image encoding, transfer and server work. These
timers span different processes, so the residual is not an encoder timer.

| Mean of eight requests | 512 tokens | 1024 tokens | Increase |
| --- | ---: | ---: | ---: |
| Complete HTTP wall | 1,145.8 ms | 1,590.9 ms | 445.1 ms |
| Engine prompt | 900.4 ms | 1,214.6 ms | 314.2 ms |
| Engine generation | 106.3 ms | 109.3 ms | 3.0 ms |
| Outside engine timers | 139.1 ms | 267.0 ms | 127.9 ms |

The 1024-token cap added 522.4 prompt tokens on average. Engine prompt
time accounts for about 71% of the observed wall increase; work outside
the engine timers accounts for about 29%. Two 512-token prompt times were
759 and 767 ms, while the other six were about 940-950 ms at similar
prompt lengths. Both reported zero cache reuse. The cause of that spread
is unknown, so a prompt-kernel change still needs its own short paired
operation and API check before claiming a gain. The saved requests and
response timers are in the held-out evidence archive above.

## Request-scoped cap assessment

The current image cap is fixed when the resident sidecar starts.
`serve/config.py` accepts it as model configuration;
`serve/engine/vision.py` passes it as `--max-tokens`, and the sidecar
uses it for both startup workspace sizing and image resize. Its `ENC`
protocol carries only image and output paths. The image cache keys by
content alone, so a request cap cannot be added safely without including
the cap in cache identity. Video already has separate per-job options.

A single resident sidecar could allocate for 1024 tokens at startup and
apply 512 or 1024 during each image resize. The request contract, `ENC`
protocol, cache key and mixed-cap concurrency would all need coordinated
changes. That would retain one model and encoder, but keep the higher
workspace allocation while serving fast requests. The current two
mutually exclusive on-demand profiles remain the verified choice until
that path is implemented and tested. The next section records a sidecar
protocol check toward that path.

## Sidecar cap protocol

The candidate native sidecar accepts `max_tokens=N` on an `ENC` command. It
rejects malformed values and caps above the workspace allocated at
startup. An `ENC` without the option retains its existing behavior.
The server does not yet send this option, so the two installed on-demand
profiles remain the available operating choices.

On the RTX 8000 at 250 W, a candidate built with the guarded FP16 vision
option served one held-out document image at 512 and 1024 tokens in the
same sidecar process. Each embedding file matched the installed
single-cap sidecar byte for byte: 475 rows at 512 and 1,008 at 1024.
An over-limit cap and a malformed cap were refused without writing an
embedding file. The old sidecar reported 83 and 181 ms of encode work;
the candidate reported 83 and 178 ms. These single-image timings check
for a gross regression, not an alternating speed gain. An initial build
used the BF16 option and was much slower; the final build used the same
guarded FP16 option as the installed sidecar.

The candidate source and binary are saved privately. The installed
sidecar source and binary were restored to their original hashes. The
private protocol evidence archive has SHA-256
`1dfb5006c2b0e1ec178443ceb179d84f68a6e51719e5352a4819e9ebb4860241`.
Temporary embedding files and containers were removed, the text API
returned HTTP 200, and free GPU memory returned to 27,746 MiB.

A parser check used an image filename containing a space and the literal
`max_tokens=`. It remained part of the filename. Default 1024-token and
explicit 512- and 1024-token requests matched the earlier embedding
hashes. Malformed and over-limit caps were refused without output files.
The final candidate is saved privately; the installed runtime was
restored. The parser-check archive SHA-256 is
`0a74daaaa23132519006ef87d1be4115bc65517bf5aca0a0a8b44972ba77aef6`.

The changed `vision.cpp` translation unit also compiled with MSVC 19.44
in C++20 mode with `BASALT_VISION_CUDA` defined. The temporary object was
removed. This checks Windows syntax and headers; the available CUDA 12.8
toolkit is below the project's CUDA 13 build requirement, so a linked
Windows sidecar and its runtime behavior remain unverified.

The server now accepts a request-level `image_max_tokens` up to the
resident encoder's startup limit. The cache includes the requested cap
in its image identity. A local mock check alternated 512 and 1024 for
the same image and reused the matching entry. The native check follows.

## Installed llama.cpp document check

Measured 2026-12-11 at 250 W. The installed llama.cpp build 12977 served
the same eight held-out document images and questions with a 1024-token
image cap and FP16 K/V. One separate document image warmed the process;
its 45.081-second first use is excluded. All eight timed requests returned
HTTP 200 with zero cached prompt tokens. Each pair reported the same
prompt-token count in both engines.

| Held-out eight documents at 1024 tokens | Sandstone | llama.cpp |
| --- | ---: | ---: |
| Case-insensitive exact published-answer matches | 7/8 | 7/8 |
| Mean complete HTTP wall | 1.591 s | 2.154 s |
| Free GPU memory beside the text API | 4,196 MiB | 10,816 MiB |

All eight answers match across engines after trimming and collapsing
whitespace and ignoring case. Both miss strict exact match on the same
punctuation-only row. Sandstone took about 26% less complete time in
these separate-process runs, which are a directional screen, not an
alternating performance comparison. Sandstone uses NVFP4 weights and
MTP; llama.cpp uses Q4_K_M weights and no drafting. Those differences
also prevent interpreting the memory figures as an encoder comparison.
Eight documents do not establish overall quality equivalence.

The private comparison archive contains the request hashes, native and
llama.cpp responses, wall times, GPU sample and server log. The images
and their hashes are in the earlier held-out archive. The comparison
archive SHA-256 is
`032f75a6a69693922a3932bb5613ff6b8d1c7d120f8a80cd047b48e2e06333ae`.
The temporary container auto-removed, the text API returned HTTP 200,
and free GPU memory returned to 27,746 MiB.

## Request-level cap in one native process

Measured 2026-12-12 at 250 W with server commit `3c2c19f27`, the saved
native sidecar SHA-256 `ca63acf09b61bfb809439e1db92c59da3eb814f29d591d3035b194c669a5f6d5`,
FP16 K/V, 4096 context and no drafting. The same document image and
question ran at 512, 1024, then 512 tokens in one process. All three
requests returned HTTP 200 and named the same title.

| Request cap | Prompt tokens | Complete HTTP wall |
| --- | ---: | ---: |
| 512 | 516 | 2.160 s |
| 1024 | 1,021 | 2.270 s |
| 512, repeated | 516 | 1.692 s |

The first and repeated 512 timings differ by 468 ms, so these runs
check function and cache separation, not a speed gain. A direct
sidecar check used one process and found 494 and 999 image tokens;
the repeated 512 image reused its entry. The private evidence archive
SHA-256 is `32f60a1f06c5adbaeb594a1e9adfe315928cef55b1cdb15c3e25c2b533d99b61`.
The temporary container auto-removed, the text API returned HTTP 200,
and free GPU memory returned to 27,746 MiB.

The [paired mixed-cap profile](turing-vision-mixed-cap-profile.md)
locates the added time in native image prefill. Owner TBD: broader
document quality and Windows and Blackwell runtime checks.

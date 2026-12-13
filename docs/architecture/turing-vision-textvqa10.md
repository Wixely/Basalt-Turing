# Turing scene-text comparison with llama.cpp

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

At a 512-token image cap, Sandstone and installed llama.cpp read the same
ten [TextVQA](https://textvqa.org/dataset/) validation images. Their full
prompt-token counts match on all ten questions. llama.cpp answers one more
question correctly and is 125 ms faster per warm request on the common
last nine. Sandstone's first request is much shorter, while llama.cpp's
first request has a large unisolated initialization cost.

## Fixed inputs and scoring

The [dataset copy](https://huggingface.co/datasets/mm-eval/TextVQA) is pinned
to revision `947a10be5447e8f158b61ba3b3015e0567096562`. The ten image
payloads, row IDs and selection rule were frozen before either run. The
[native budget check](turing-vision-plan.md#published-scene-text-check)
contains the 512/1024 comparison and full selection method. All questions
use the published text plus the same short-answer instruction. Each model
receives identical JPEG bytes and the same 512-token image limit.

Scores below count an answer correct if its case-insensitive, trimmed text
matches at least one of the ten published answers after simple punctuation
normalization. A consensus diagnostic credits at most one point when three
annotators match. Neither is an official TextVQA score. The ten questions
are too few to establish broad quality equivalence.

| Row | Sandstone | llama.cpp | Published match |
| ---: | --- | --- | --- |
| 0 | Dakota Digital | Dakota Digital | Both |
| 1 | Copenhagen | Copenhagen | Both |
| 3 | Bowmore | Bowmore | Both |
| 5 | 22 | 22 | Both |
| 6 | 2:27 | 2:27 | Neither |
| 12 | Bud Light | bud light | Both |
| 16 | Jim Beam | Red Label | llama.cpp |
| 23 | select your keyboard | select your keyboard | Both; one annotator |
| 24 | Warning | warning | Both |
| 26 | Willis | Willis | Both |
| Any published answer | 8/10 | 9/10 | |
| Consensus diagnostic | 7.33/10 | 8.33/10 | |

The different row-16 answer can arise from quantization, image processing
or model execution; this check does not isolate its cause. Both engines
miss row 6's published clock time. The native pack is NVFP4 and the
installed llama.cpp GGUF is Q4_K_M.

## Runtime comparison

One RTX 8000, 250 W limit, Linux. Both use context 4096, FP16 K/V, one
request slot, drafting off, temperature zero, seed 42, normal EOS, a
32-token output cap and thinking disabled. Prompt reuse is disabled in
llama.cpp; engine-level prompt reuse was not captured for the native API.
The native score uses the two 512-token process runs in A/B/B/A order from
the [budget check](turing-vision-plan.md#published-scene-text-check).
llama.cpp is build 12977, commit `1579b0254`, with eight CPU threads,
GPU layers 99 and flash attention enabled. Each process loads its model
before request timing starts.

| Complete response | Sandstone 512 | llama.cpp 512 |
| --- | ---: | ---: |
| First request after load | 1.740 s mean of two runs | 45.394 s |
| Common last nine, mean | 1.359 s | 1.234 s |

llama.cpp's last-nine mean is 10.2% below the native mean. Its first
request contains 35.944 s in reported prompt timing and 9.434 s in five
reported output tokens. The cause remains unisolated, so that first
request is reported separately. The retained native responses also report
prompt and output timings for these same questions. On the common last
nine, averaging both native 512-token runs gives:

| Mean per request | Sandstone 512 | llama.cpp 512 |
| --- | ---: | ---: |
| Prompt work reported by engine | 975.050 ms | 1075.986 ms |
| Output work reported by engine | 69.006 ms | 85.425 ms |
| HTTP wall minus reported engine work | 314.844 ms | 72.115 ms |
| Complete HTTP wall | 1358.900 ms | 1233.527 ms |

The remainder includes image encoding, API preparation and transport. It
is a subtraction of timers with different boundaries, not a direct encoder
measurement. Sandstone reports less prompt and output work, yet takes
125.373 ms longer end to end; the measured gap therefore sits outside
those two engine timings. The private archive retains the per-request
timings used for this calculation.

A separate resident sidecar run encoded three of these exact JPEGs at the
512-token cap. Rows 1, 3 and 16 reported 253, 246 and 253 ms respectively,
with 480–486 image tokens. The downloaded bytes matched the archived image
hashes. These three encoder times are a short screen, not an average over
all nine requests or a synchronized API trace. They account for much of
Sandstone's non-engine time and make the encoder the first optimization
target. The private timing record is under `build/vision-api-probe` on the
test host; the generated embeddings and duplicate images were removed.

The [private native archive](turing-vision-plan.md#published-scene-text-check)
contains all ten image bytes, native requests, 40 responses, configurations
and alternating timings. Its SHA-256 is
`58d648a9def4a6d2b10bd235aed21c27b00ed45f5c8b40490acef41d538dc9ff`.
The private llama.cpp archive contains request hashes, all ten responses,
client times, engine log and the score inputs. Its SHA-256 is
`4b4aebb91ec9a1e96b1c93da983714fe3acc1fdac3a523ece5573198391123a5`.
Off-machine copies and all 100 native and 16 llama.cpp manifest entries
verify. The temporary server and duplicate image/request copies were
removed. The original text API is healthy and images remain disabled.

The [FP16 encoder experiment](../precision/turing-vision-fp16.md) reduces
warm API time on three of these questions, with one capitalization change
across the ten-answer slice. The first paired MMStar and DocVQA screens retain
their exact-match scores. Next action, owner agent: profile the remaining
vision path and expand quality. Owner TBD: equal-precision llama.cpp comparison.

## Refreshed single-process screen

Measured 2026-12-11 at a 250 W limit. The ten frozen JPEGs and questions
above were sent in the same order to the installed-sidecar Sandstone build,
llama.cpp and the guarded FP16-sidecar Sandstone build. Each process served
one separate warm-up image before the ten timed requests. Model loading
and warm-up are excluded. Both Sandstone builds used the committed half2
prompt converter, a 512-token image cap and media-only checkpoints. The
other request settings match the earlier comparison. The installed text
API remained resident throughout.

| Complete HTTP wall, mean of ten | Seconds | Published-answer matches |
| --- | ---: | ---: |
| Sandstone, installed image sidecar | 1.132502 | 8/10 |
| Sandstone, guarded FP16 image sidecar | 0.957905 | 8/10 |
| llama.cpp | 1.278753 | 9/10 |

The guarded FP16 process took 25.09% less complete-response time than
llama.cpp in this screen. Each of its requests took 0.917 to 1.019 s;
llama.cpp took 1.184 to 1.372 s. All thirty timed requests returned HTTP
200 and stopped normally. Prompt-token counts matched between engines on
all ten questions. Sandstone reported zero reused tokens. llama.cpp reused
one token on the last six questions, a small advantage for its timings.
The image URLs were adjusted for llama.cpp's `--media-path` resolution;
the JPEG bytes and question text were unchanged.

The guarded sidecar preserved nine installed-sidecar responses byte for
byte. Row 24 changed only from ` Warning` to ` warning`, leaving its
case-insensitive score unchanged. On row 16, Sandstone still answers
`Jim Beam` while llama.cpp answers the published `Red Label`. Native NVFP4
and llama.cpp Q4_K_M weights still differ, so this speed comparison does
not imply equal precision.

The guarded Sandstone process reported 749.15 ms of prompt work and
68.98 ms of generation work per request; llama.cpp reported 1096.30 and
92.78 ms. Subtracting these timers from HTTP wall leaves 139.78 and
89.67 ms respectively. The timer boundaries differ, so the remainder
only locates further work approximately. The initial llama.cpp warm-up
took 44.336 s, consistent with the earlier first-use anomaly; it is
separate from the table.

The native engine hashes were
`94454fe0510d3997e1187086c7200fc2f0de8e3147974ae0a4e323961fffce44`
and `3b120042b1e9ee1af6700be723ae9520e7e38140d3391052948579de58b542bb`.
The guarded FP16 sidecar hash was
`7ac047f087f5d8309d2409feba6723ad9139f05130a7f1814f2889b53fc3a805`.
The private response, configuration, input-hash, timing and log archive
has SHA-256
`88a12c9500978bfb97836a3378bc86738ed1011d103996480be8f0986bd5f43c`.
Source and binary backups were restored, all temporary containers were
removed, and the installed API returned HTTP 200.

The three processes ran in one order without ABBA repetition. This is a
directional lead on ten scene-text images, with a one-answer quality gap.

## Current on-demand build check

Measured 2026-12-11 at a 250 W limit. The current guarded FP16 sidecar
adds four-worker image resizing to the previous image path. One fresh
on-demand process served an excluded document warm-up, then the same ten
scene-text requests above in dataset order. The model, image cap, request
bytes and text API residency were unchanged. All ten returned HTTP 200,
reported zero prompt reuse and retained the earlier guarded build's
answers and token counts. The score remains 8/10.

Complete HTTP time averaged 0.952814 s, with a 0.913129 to 1.019374 s
range. Reported prompt and generation work averaged 750.03 and 86.65 ms.
The 116.13 ms difference from HTTP wall spans encoder, handoff and API
work across different timers. The earlier guarded run averaged 0.957905 s,
and the earlier llama.cpp run 1.278753 s. This separate-process check
supports the current build's approximate speed, but does not update the
paired engine comparison or isolate the resize gain.

The normal engine and sidecar hashes were
`e45b3989574ef66389dd13bebd41f2cd64b3257fce22b819cc5b6714bd7e1baf`
and `de5562e345329189a9f3422866ccb63e2ef426aad1435ead4ba7b019306775de`.
The private 15-entry archive contains the raw responses, request timing,
server log and binary/source identities. Its SHA-256 is
`7c37928eb84f0b9c3d7eda659836e1d912791287c3f68896d893b63c989576ae`.
After the run the temporary container was absent, the installed text API
returned HTTP 200 and free GPU memory returned to 27,746 MiB.

Next action, owner agent: run a short paired current-build comparison with
llama.cpp and isolate the remaining prompt cost. Owner TBD: broader
equal-precision and quality coverage.

## Paired clean-build spot check

Measured 2026-12-11 at a 250 W limit. The current clean vision engine
and guarded FP16 sidecar ran against the installed llama.cpp build on
frozen TextVQA rows 0, 16 and 24. Fresh processes alternated Sandstone,
llama.cpp, llama.cpp, Sandstone. Each served the same excluded fine-print
warm-up image before the three questions. Both engines used the same
JPEG and question bytes, 512 image tokens, context 4096, FP16 K/V, one
request at a time, no drafting and no prompt reuse. All twelve timed requests
returned HTTP 200, with identical prompt-token counts and zero cached
tokens. Model loading and warm-up are outside response timing.
The on-demand native process reserved two slots; llama.cpp reserved one.

| Complete HTTP wall, mean of three | Sandstone A1 | llama.cpp B1 | llama.cpp B2 | Sandstone A2 |
| --- | ---: | ---: | ---: | ---: |
| Seconds | 0.947863 | 1.321727 | 1.276221 | 0.945804 |

The paired means are 0.946833 and 1.298974 seconds: Sandstone uses
27.11% less complete-response time on these three questions. Its mean
reported prompt work is 751.62 ms versus 1116.79 ms for llama.cpp.
The timer boundaries differ, and outputs have different lengths on the
camera question. Both engines answer that question and row 24 correctly;
llama.cpp alone matches the published answer on row 16. The three-row
diagnostic score is 2/3 versus 3/3. The earlier ten-row quality and
speed screen above provides broader, still limited coverage.

The two llama.cpp model loads took 50.8 and 31.3 seconds, and its
excluded warm-ups took 44.42 and 44.75 seconds. The cause of the
first-use cost remains unisolated. Its timed process means differed by
3.5%; Sandstone's differed by 0.2%. These are two process observations
per engine, not a population error bar.

The native engine and sidecar SHA-256 values were
`fc22591430cc5ae747d2a39e6fb87388641fe49549989ce444dbca45e32c44a9`
and `de5562e345329189a9f3422866ccb63e2ef426aad1435ead4ba7b019306775de`.
The private 40-entry archive retains exact inputs, commands, responses,
timings and server logs. Its SHA-256 is
`ff555d60b181d0e013b15efb3bf95faa4b6c90dcad81f2295a9a9506e25312cb`.
All temporary containers exited; the installed text API returned HTTP
200 and free GPU memory returned to 27,746 MiB.

Next action, owner agent: qualify broader image quality and the
on-demand service boundary before enabling vision by default. Owner
TBD: equal-precision llama.cpp comparison.

## Fused prompt build against installed llama.cpp

Measured 2026-12-12 at 250 W. The committed prompt FFN scale fusion
(`8b789d189`) served the same excluded fine-print warm-up and frozen
TextVQA rows 0, 16 and 24 as the installed llama.cpp build. Both used
context 4096, FP16 K/V, one request, a 512-image-token cap, no drafting,
temperature zero, seed 42 and zero prompt reuse. Prompt-token counts
matched on all three images. The original text API remained resident.

| Complete HTTP wall (s) | Row 0 | Row 16 | Row 24 | Mean |
|---|---:|---:|---:|---:|
| Sandstone | 0.951281 | 0.930159 | 0.906381 | 0.929274 |
| llama.cpp | 1.368629 | 1.345283 | 1.277852 | 1.330588 |

Sandstone used 30.16% less complete-response time in this single-process
comparison. It reported 733 ms mean prompt work; llama.cpp reported
1,126 ms. Row 0 used three generated tokens in Sandstone and five in
llama.cpp; the other two rows used the same generated counts. Both
answered rows 0 and 24 correctly. llama.cpp alone matched the published
answer on row 16, retaining the 2/3 versus 3/3 diagnostic score.

The excluded warm-ups took 48.81 s in Sandstone and 45.77 s in llama.cpp.
Sandstone's `/health` can return HTTP 200 while `loaded` is false. Its
engine log shows weight loading from 02:43:39 to 02:44:29 and the first
response at 02:44:31, so the client span includes model loading.
llama.cpp had finished loading before its warm-up; its log reports
35.91 s of prompt work and 9.84 s of generation for that request.
These warm-up spans have different boundaries.

This is a directional result from one Sandstone process followed by one
llama.cpp process. The earlier ABBA check above measured a 27.11% lead
on the preceding Sandstone build. Native NVFP4 and llama.cpp Q4_K_M
weights differ, so neither result establishes an equal-precision lead.

The native engine SHA-256 was
`0d6f638876eb6eaa882bf73673eb419f9708f8db0cd98763ce01dd58c6b81739`;
its FP16 image sidecar SHA-256 was
`de5562e345329189a9f3422866ccb63e2ef426aad1435ead4ba7b019306775de`.
The installed llama.cpp image ID was
`612cb22b23690341a28551b1c3d3401e7dd27d30cc66ec02b002e1a75c002081`.
Its GGUF SHA-256 was
`e11441c6ceb9c824e86ac14bd6bdf47a67342da598e7a725e12a7fc6c3223311`;
the projector SHA-256 was
`b3a864b6ba94e38dca0c904b1a5cca118b1e99f2eee3fb0de2d82faf41d55280`.
The private evidence archive has SHA-256
`6b436fef34a8d282dd9af00b62d98d9c525cb5a6617c8b571a795ec9b9849595`.
It retains exact inputs, commands, responses, timings and logs. Both
temporary containers and the copied runtime were removed; the installed
text API returned HTTP 200.

Next action, owner agent: expand paired image quality and check the
on-demand service boundary before enabling vision by default. Owner
TBD: an equal-precision llama.cpp comparison.

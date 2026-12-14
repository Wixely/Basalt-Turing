# Turing prompt FFN weight cache

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

The off-by-default `SANDSTONE_TURING_FFN_CACHE` build option requires
`SANDSTONE_TURING_PROMPT_480`. On sm_75 it retains converted FP16 copies of
the first matching FFN gate and up matrices, up to 8 GiB. It allocates
prompt workspace and accounts for K/V admission before choosing how many
matrices to retain. Prompt products from 480 rows use the retained copy;
the other products keep their existing routes. No serving code or Blackwell
product changes. The cache is freed with the model.

## Operation check

At the real 17,408 x 5,120 FFN geometry and 494 prompt rows, the short
probe in the [projection record](turing-vision-projection-qualification.md#retained-ffn-weight-screen)
matched ordinary FP16 output bit-for-bit across 8,599,552 values in each
of two runs. Weight conversion took 686.362 and 686.090 us; retaining the
weight removed about 0.71 ms from each ordinary FP16 product. The sampled
double-precision reference check had maximum absolute error 0.0000227 and
maximum relative error 0.00000280. One retained matrix needs 170 MiB.

## Matched prototype request check

Two private builds differed by the guarded cache definition. Four fresh
processes ran in baseline, candidate, candidate, baseline order. Each
loaded the same Qwen3.8-27B native pack and vision sidecar, then served one
DocVQA warm-up followed by the same TextVQA photo. The model used 4096
context, a 512-token image cap, FP16 K/V, one request slot and no drafting.
Requests used temperature zero and seed 42. Every request returned HTTP
200, the photo reported 534 prompt tokens and zero cached tokens, and the
answers were identical across builds. The RTX 8000 power limit was 250 W;
post-request SM clock samples were 1620 MHz.

| Process | Photo wall | Reported prompt | Free VRAM after request |
| --- | ---: | ---: | ---: |
| Baseline A1 | 1.202938 s | 820.5 ms | 9332 MiB |
| Candidate B1 | 1.192405 s | 807.7 ms | 5252 MiB |
| Candidate B2 | 1.194863 s | 809.6 ms | 5252 MiB |
| Baseline A2 | 1.211037 s | 820.8 ms | 9332 MiB |

The candidate saved 13.354 ms (1.11%) of complete wall time and 12.0 ms
of reported prompt work by paired means. It retained 24 matrices, using
4080 MiB beyond the baseline. A2 model loading took 40.3 s versus
15.9-16.9 s in the other processes, suggesting variable storage throughput;
loading was finished before the measured requests. Baseline photo wall
times also differed by 8.1 ms. This result is for one photo and one
memory configuration.

A separate 64-token text control after the same warm-up and photo had
identical output between A2 and another candidate process. Reported decode
time was 2175.5 ms on A2 and 2172.6 ms on the candidate. This is a short
decode check, not a paired decode benchmark.

The private prototype archive contains the candidate source, build logs,
requests, four raw response pairs, clocks and temperatures, plus the
baseline and candidate binary hashes. Its SHA-256 is
`2ae893560d48a128dc65507ddb5eec54638dcc2432adcb833578b648a2bb713f`.
The baseline and candidate binaries have SHA-256
`50b061cb7b1a76f6930a81953fd0bef73a811e69ea8e1acbfcd80b3aa0648d1d`
and `adcbece9a0c1e9b2874757cffd0e9f0b2fa7912f07ce0c501e9c59266cd4374e`.

## Final guarded source

The final cache API passed a targeted 494-row FFN probe on the RTX 8000 at
250 W. Its retained and ordinary FP16 outputs had zero bit differences
across 8,599,552 values. The retained product took 1512.038 us, the
ordinary product 2213.600 us, and MMQ 3233.792 us. The sampled CPU
reference and repeated MMQ hash matched the earlier operation screen.
The private probe source, build log and raw result have SHA-256
`0f9aa210fa15d1014e0d70228dbde223c8519c45bf152629d289487d476a08e2`.

The checked-in option uses the same cache selection with a named build
option, device selection and matrix-shape validation. Its sm_75 option-on
and option-off builds passed. The changed CUDA translation unit's standalone
`nvcc --time` phases totaled 1.246 s. The option-on binary had SHA-256
`8e0dc636f03387fa51c56ee2940038d1b03161d1903023fe47e1ddf0822137c4`.
It loaded 24 cached matrices and returned the same warm-up and photo
answers. The uncached photo reported 809.3 ms of prompt work and took
1.193586 s in HTTP wall time. This smoke check supports the final source;
the four-leg timing above belongs to the prototype binaries. The final
source, build logs, compile timings and raw responses are in a private
archive with SHA-256
`44c658c024f9c4212a2608cad00ecc3f01d236e102de883de24798d7ba1fe5ca`.
All temporary containers and sidecar copies were removed. The installed
API returned HTTP 200 and retained its original GPU memory usage.

## Short answer-identity check

Two fresh builds from the final source used the same RTX 8000, native pack,
vision sidecar and 4096-context API configuration. The baseline kept the
480-row prompt path and disabled the FFN cache; the candidate enabled both
options. At the 250 W power limit, each build served one TextVQA photo, one
DocVQA document and a 64-token text control in that order. All six requests
returned HTTP 200 with zero cached prompt tokens. The photo answer was `22`
in both builds, the document answer was `36,86,400` in both, and the complete
64-token text responses matched byte-for-byte. The candidate retained 24
matrices and used 4080 MiB more GPU memory.

The candidate's first photo request took 25.776 s, while the baseline's took
4.479 s. These cold first requests included startup work, so their wall times
do not isolate the cache. The later document requests took 1.552 and 1.529 s,
and the text controls took 2.995 and 2.998 s, baseline then candidate. One
pass per build is too small for a performance claim. The baseline and
candidate binary SHA-256 values were
`f3bbe0e06e1d8f6751d288e56ecfdfe6ce60d04dc6034b315b7a71441067b258`
and `36c2c162d66c48c3e3f4db100f6b3a1de955db68675f6978c8c84462f2ebf94f`.
The private archive of build logs, requests, responses and server logs has
SHA-256 `428f7c58146ce459b1611c13b23c9e666a8c3a56735bd1af07f961fd7a40e257`.
The temporary containers and extra binary copies were removed; the installed
API returned HTTP 200.

## Shared-host 64K memory check

With the installed 4096-context API still resident at 17,625 MiB, the
cache-enabled build started a separate FP16-K/V process configured for
65,536 context and one request slot. Its first photo request returned HTTP
503 before generation. The engine reported a 4,255 MiB K/V pool against
4,460 MiB needed for one conversation. The process exited, and its temporary
container was removed. The installed API continued to return HTTP 200.
The RTX 8000 power limit was 250 W. The private configuration and response
archive has SHA-256
`ffa07a25667371613939eed0c5441c45ffe75caf47622123fee640825167fa66`.

At 4096 context, the same candidate used 4080 MiB more GPU memory than the
cache-off build. That allocation plausibly explains the 205 MiB K/V-pool
shortfall, but this 64K check did not run a cache-off control. It establishes
that the current fixed cache cannot serve this shared-host configuration;
it says nothing about a single service at 64K or 256K. A long prompt was
unnecessary to find the admission failure.

## Admission-aware cache

The guarded cache now waits until sessions and prompt workspace exist. It
uses the remaining memory after the K/V pool's full-context requirement and
512 MiB of headroom to choose a prefix of eligible matrices. The existing
4 GiB cap still applies. Products without a retained matrix use the ordinary
FP16 prompt path, whose operation output already matched the retained path
bit-for-bit.

A short 4096-context photo check retained 24 matrices (4080 MiB), returned
HTTP 200 and answered `22`. At 65,536 context on the same shared host, the
adjusted build retained 19 matrices (3230 MiB); its K/V pool held 4.99 GiB,
and the same photo returned HTTP 200 with answer `22` and zero cached prompt
tokens. The final source, after a device-scope cleanup, passed sm_75 option-on
and option-off builds. Its 64K request again returned HTTP 200 and `22` with
19 matrices retained. These first requests include startup work and make no
performance claim. The power limit was 250 W.

The final option-on binary SHA-256 is
`0fea586102f92ae29053fad61f26776161fc68c1b55d105d18ce14da473575b9`;
the changed source file SHA-256 is
`137a56045c2a8295c8863778c91268184f0fb39105243d24b71d108be7ca8463`.
The private build, configuration, request and log archive has SHA-256
`40ac81df14abf6328f9ccc5cf91ee5659d720691fddc2e1b360142dc0783f194`.
All temporary containers and copied sidecars were removed. The installed
API returned HTTP 200 at its original 17,625 MiB GPU use.

## Pooled-fix photo pair

With the pooled-state fix from `18eafd79d` and the 480-row prompt path
in both builds, one cache-off and one cache-on process served the same
warm-up and 534-token photo at 4096 context, FP16 K/V and a 250 W limit.
Both returned HTTP 200,
` Dakota Digital`, three generated tokens and zero prompt reuse. Photo
wall time was 1.214956 s off and 1.204157 s on; reported prompt work
was 826.6 and 815.7 ms. Free GPU memory after the requests was 8932
and 4852 MiB. This fixed-order pair is diagnostic; ABBA evidence is still
needed for a performance claim.

The off/on binaries have SHA-256
`e675fdf31acb3cf8af5753124c21d4c2611141aa262c526683393814cdc3b4e2`
and `bd32b77c2576b63c0c5e5d98125877b3ebef2d62f13d1072cd9158c6eaa13119`.
The private build, request and response archive has SHA-256
`e4de999d8035b9bdb2b56101e29183f24328f96304191171fcccfb4e438a6cda`.
The original test binary was restored, temporary containers were removed,
and the installed API returned HTTP 200.

## Larger admission-aware cache

Measured 2026-12-11 on the RTX 8000 at 250 W. The same 4096-context,
one-slot vision build used a 4 or 8 GiB cache cap. Four fresh processes ran
4 / 8 / 8 / 4 GiB; each served one excluded DocVQA warm-up followed by
documents 00 and 14. Both images used the 512-token cap, FP16 K/V, the
BF16 sidecar from that build cache and media-only checkpoints. The
installed text API stayed resident. All 12 requests returned HTTP 200,
with zero prompt reuse
and identical answers and token counts for each image.

| Process | Cap | Document 00 wall | Document 14 wall | Free VRAM after requests |
| --- | ---: | ---: | ---: | ---: |
| A1 | 4 GiB | 1.166650 s | 1.413538 s | 5250 MiB |
| B1 | 8 GiB | 1.161105 s | 1.406782 s | 2190 MiB |
| B2 | 8 GiB | 1.156874 s | 1.405529 s | 2190 MiB |
| A2 | 4 GiB | 1.169392 s | 1.413983 s | 5250 MiB |

The 8 GiB cap retained 42 matrices, or 7140 MiB, versus 24 matrices and
4080 MiB under the 4 GiB cap. Paired means save 9.032 ms (0.77%) on
document 00 and 7.605 ms (0.54%) on document 14. Reported prompt work
fell by 8.55 and 9.35 ms. The two-document mean saves 8.318 ms (0.64%)
of complete wall time. This is a small, repeatable gain on the two frozen
requests; the additional 3060 MiB leaves little room for other GPU work.

Both measured binaries were rebuilt from the same source snapshot. An
earlier pass used a 4 GiB binary whose build cache had not recompiled the
refreshed source files. Its timings were excluded from the cap comparison.

At 65,536 context on the same host, both caps selected 19 matrices and
3230 MiB because the full K/V admission requirement limited the cache.
Both served document 00 and generated the same 64-token text response,
with 6098 MiB free afterward. Those first-request wall times included
variable model loading and are not compared as a speed result. This check
does not establish 256K or concurrent vision admission.

The 4 and 8 GiB engine SHA-256 values were
`e45b3989574ef66389dd13bebd41f2cd64b3257fce22b819cc5b6714bd7e1baf`
and `eaa22d3741952d8c428656b2282cd1c32efd57c65e0abe7dcdc35613db7f668a`.
The private 44-entry evidence archive contains the source pair, build logs,
configurations, exact requests, responses, timers and engine logs. Its
SHA-256 is `c719ab05f1106b5e8b09278ac9789a1c4075b408890076c91aaf8c190c825c43`.
The temporary containers were removed, and the installed API returned
HTTP 200 with its original GPU use.

The build option remains off by default. The 8 GiB cap benefits a single
image request on this shared host at 4K while leaving only 2190 MiB free.
Owner agent: expand paired image quality and check a less memory-intensive
product gain before considering a default. Owner TBD: Windows, Blackwell
runtime and concurrent vision checks.

## Short-prefix cache screen

The photo stage map spends about 74 ms reading 20 text tokens before its
image rows. At 250 W, a private operation check reused the existing
17,408 x 5,120 FFN cache path at 20 rows. The cached and ordinary FP16
products matched every output bit, and both runs passed the sampled
CPU-double check. Warmed CUDA-event microseconds per product were:

| Run | Cached FP16 | Packed MMQ | Ordinary FP16 |
| --- | ---: | ---: | ---: |
| 1 | 496.285 | 282.266 | 1139.712 |
| 2 | 497.158 | 286.410 | 1138.138 |

The cached product was about 74% slower than packed MMQ at this width.
The probe links an older pinned MMQ test library, so the exact ratio is
directional for the current engine; the large gap does not warrant an
API candidate. Keep the converted cache on its measured large-row path.
The private source, commands, binary identities and raw results have
SHA-256 `79790c2aa10a05d5f5a557bc418bf1dcc7ebf1d77c7658a48cb0d72f40a07b7b`.
The probe binary and temporary containers were removed, and the text
API returned HTTP 200. Next action, owner agent: target the image-row
weight conversion and FP16 products without routing short text through
the cache.

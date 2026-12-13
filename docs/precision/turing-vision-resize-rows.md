# Parallel image resize rows on Turing

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

The guarded FP16 image sidecar spends 17 to 21 ms resizing each of two
frozen DocVQA documents. Its horizontal bicubic pass takes 14 to 18 ms;
the vertical pass takes about 3 to 4 ms. Horizontal output rows do not
depend on each other. The candidate splits large horizontal passes across
up to four CPU threads while retaining the same tap weights, accumulation
order within each pixel and rounding. Small images stay on one thread.

One RTX 8000 at a 250 W limit, one resident sidecar process per run,
512 image-token cap, guarded FP16 encoder and the same native model pack.
The two JPEGs are DocVQA rows 00 and 14 from the frozen sample. An isolated
source checkout held the candidate; the installed text API stayed resident.
Each process warmed up on a separate image, then encoded both documents.
Process order was baseline / candidate / candidate / baseline. The sidecar
reported these complete `ENC` times in milliseconds:

| Document | Baseline A1 | Candidate B1 | Candidate B2 | Baseline A2 |
| --- | ---: | ---: | ---: | ---: |
| 00 | 113 | 102 | 99 | 114 |
| 14 | 97 | 91 | 86 | 107 |

The two-document mean fell from 107.75 to 94.50 ms, a 13.25 ms or 12.30%
sidecar gain. These integer timings include image decode, resizing, GPU
encoding and embedding-file writing. The stage timer placed the two
resizes at 21.34/17.17 and 21.47/17.27 ms in the baseline processes,
versus 8.63/10.07 and 8.32/6.97 ms in the candidate processes. File
writing varied across runs, so the stage result is stronger evidence for
the specific CPU change than the complete sidecar difference. This check
does not establish an API-level gain.

Both candidate embeddings matched the baseline byte-for-byte in every
process. Their SHA-256 values were
`fb701469d5b8841090d5ce840e812453a6b9b70c237fd1323665d45de42bc847`
and
`c97f3bb60bb330a173e6193867e9988344c01243e73c49be518c46167dc69d34`.
The candidate sidecar SHA-256 was
`543f70df49395269ff0106eca92d1c38c32427e34d9b4d45cedd676fd682a666`;
the diagnostic baseline was
`141066abaead80baa5e680a75b493f31bb10a4d91aadeef4da66e32fe4ca5dc6`.
Both contain stage-print instrumentation; the candidate also changes
the resize calculation schedule. The candidate source is the local tree
after `12c82f2ba` with the row split in `src/vision/preprocess.cpp`.

The existing resize reference test and pixel-limit test passed against
the rebuilt candidate library. A separate directional check encoded all
30 frozen DocVQA images once with each sidecar. Every embedding file
matched byte-for-byte; mean sidecar time was 97.00 ms for the baseline
and 86.03 ms for the candidate. This second check ran baseline then
candidate, so its timing is a screen rather than a paired speed claim.
The ten frozen TextVQA photos also produced identical embedding files;
their mean sidecar times were 75.9 and 70.6 ms in the same one-way order.
Together these checks cover 40 saved images without rerunning the model
quality suites, since the model receives the same embedding bytes.

## Short API comparison

The same engine binary, SHA-256
`e45b3989574ef66389dd13bebd41f2cd64b3257fce22b819cc5b6714bd7e1baf`,
served a warm-up and the two documents in each of four fresh processes.
Only the sidecar changed. Context was 4096, FP16 K/V, one running request,
no drafting, a 512-token image cap and media-only checkpoints. The power
limit was 250 W. The installed text API stayed resident. Complete HTTP
wall times in seconds were:

| Document | Baseline A1 | Candidate B1 | Candidate B2 | Baseline A2 |
| --- | ---: | ---: | ---: | ---: |
| 00 | 0.987494 | 0.979257 | 0.972247 | 0.990852 |
| 14 | 1.236649 | 1.225921 | 1.224726 | 1.236832 |

The candidate saved 13.421 ms on document 00 and 11.417 ms on document
14, or 12.419 ms across the two. All eight timed requests returned HTTP
200, with identical answers, token counts and zero reused prompt tokens.
Model loading was excluded from request timing. It varied substantially,
making this four-process check slow despite the two-request fixture.
The two images do not establish a general API speedup.

The private evidence archive retains the raw logs, exact commands,
40-image hash lists, API responses and timings, source pair, build and
test outputs, and binary hashes. Its SHA-256 is
`5410ea46561c946f576fdcee3bda0f6e4649714eb7b02a428aa651487f5ba204`.
All temporary containers and embedding files were removed. The installed
text API returned HTTP 200 afterward.

## Worker-count screen

An isolated eight-worker build encoded documents 00 and 14 plus TextVQA
photo 24 in four-worker / eight-worker / eight-worker / four-worker order.
All three embedding hashes matched in all four processes. Mean resize
time fell by 0.68, 1.05 and 0.30 ms respectively. Complete sidecar times
did not show a gain: embedding-file writes varied by more than those
resize differences. The four-worker source and sidecar were restored.
The 250 W screen's source pair, build log and raw timing archive has
SHA-256
`7d615e2b6e298f4a7c4a4bd4afa10095cfbaf3afe2fe64fe79cb7bbc3d2c6c86`.
No benchmark container remains.

## Two-slot service check

One isolated API process combined the four-worker resize, guarded FP16
encoder, FP16 K/V, 512-token image cap and media-only checkpoints at
4096 context. With the installed text API still resident, it warmed on
one document, accepted a TextVQA photo and DocVQA document 0.1 seconds
apart, then served a 64-token text control. The power limit was 250 W.
All four requests returned HTTP 200 with zero reported prompt reuse.
The photo answered ` warning`, the document answered `LSE`, and the text
control matched the saved 64-token response. The overlapping photo and
document took 0.990 and 1.751 seconds respectively; these are service
behavior observations, not a concurrency speed comparison.

While both APIs were loaded, GPU memory free was 4,836 MiB. After the
test process exited, it returned to 27,746 MiB and the installed text
API returned HTTP 200. This one pair does not qualify broader
concurrency. The private configuration, requests, responses, memory
samples and server log have SHA-256
`031d773159b2f5ecbb2bfd263431957ff61966a06632e16ed84d2474aff8785a`.
The temporary container exited without pruning shared images or volumes.

## On-demand lifecycle

The normal guarded FP16 sidecar was rebuilt without stage-print
instrumentation. Its SHA-256 is
`de5562e345329189a9f3422866ccb63e2ef426aad1435ead4ba7b019306775de`.
Two document embeddings matched the earlier diagnostic build byte for
byte. The tested on-demand runtime uses that sidecar and the 4 GiB
admission-aware engine, SHA-256
`e45b3989574ef66389dd13bebd41f2cd64b3257fce22b819cc5b6714bd7e1baf`.
The runtime checkout occupies 90 MiB on the host; it was moved from the
test location, leaving no second copy for this deployment.

The loopback-only process started from read-only runtime and model mounts
in an auto-removing container. One document, another document and a
64-token text control returned HTTP 200 with the saved answers and token
counts. After shutdown, a restart served the first document again with
the same answer. The first image requests overlapped model loading and
took 7.901 and 11.889 seconds on the two starts; these are startup checks,
not warm latency results. Stopping removed the container and its temporary
embedding files. Free GPU memory returned from about 4.8 GiB with both
APIs loaded to 27,746 MiB; the installed text API remained healthy.

The private 12-entry lifecycle archive retains the exact launch and stop
commands, configuration, request responses, logs and clean build output.
Its SHA-256 is
`e2894b3f5018b9e405006c8ddc2b3e6557d6db84fb980cd42e15c25654cbcdfa`.
The vision process remains stopped between uses because keeping both APIs
loaded leaves little free GPU memory on this shared host.

Next action, owner agent: compare the current image path with llama.cpp in
a short paired run, then target the measured prompt cost. Owner TBD:
Windows and Blackwell runtime checks.

## Clean on-demand engine check

Measured 2026-12-11 at a 250 W limit. The on-demand engine was rebuilt
cleanly from current source after an incremental build retained a stale
parser object. The new executable SHA-256 is
`fc22591430cc5ae747d2a39e6fb87388641fe49549989ce444dbca45e32c44a9`;
the guarded FP16 sidecar and normal on-demand settings are unchanged.
An excluded document warm-up, one scene-text photo and a 64-token text
control returned HTTP 200 with the saved answers and token counts. The
warm photo completed in 0.991 s and reported 775.5 ms of prompt work.
This is a smoke check, not a paired speed comparison.

The private clean-build and response record is retained in the
[overlap check](turing-vision-bounded-drain.md#clean-runtime-overlap-check).
After the test, the temporary service stopped and its container was
removed. The installed text API returned HTTP 200, and free GPU memory
returned to 27,746 MiB. Next action, owner agent: run a short paired
current-build scene-text comparison with llama.cpp.

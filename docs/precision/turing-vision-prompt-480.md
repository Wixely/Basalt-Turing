# Turing 480-row vision prompt experiment

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

The RTX 8000 document trace attributes 80.9% of selected engine prompt
GPU kernel time to NVFP4 MMQ products. The existing FP16 prompt product
can replace the FFN gate, up and down products at the document's 494-row
image chunk. The experiment also routes projection matrices with at least
5,120 output rows through that product; the 1,024-row K/V products retain
MMQ.
`SANDSTONE_TURING_PROMPT_480` tests a 480-row cutoff on sm_75 and is off
by default. It affects text prompts in the same row range as well as images.
The Blackwell branch and serving interface are unchanged.

## Real-shape operation screen

The existing Turing prompt-product parity test was copied privately and
run at 384, 448, 480, 494 and 512 rows. The table shows its contiguous
output case at the two Qwen3.8-27B FFN dimensions. Timing uses ten warmups
and ten CUDA-event calls on the RTX 8000 at a 250 W limit; quantization is
outside both product timings. The idle original API stayed resident.

| Product, input rows | FP16 product | MMQ product | FP16 change |
| --- | ---: | ---: | ---: |
| 17408 x 5120, 384 | 1872.7 us | 1908.5 us | 1.9% faster |
| 5120 x 17408, 384 | 2057.0 us | 1875.1 us | 9.7% slower |
| 17408 x 5120, 480 | 2134.6 us | 2507.2 us | 14.9% faster |
| 5120 x 17408, 480 | 2331.0 us | 2474.0 us | 5.8% faster |
| 17408 x 5120, 494 | 2143.6 us | 2521.2 us | 15.0% faster |
| 5120 x 17408, 494 | 2339.2 us | 2502.1 us | 6.5% faster |

The 494-row test passes its CPU-reference samples, zero and extreme-scale
inputs, relocated rows and graph replay. Maximum absolute error against
the MMQ outputs is 0.002249 for the first shape and 0.004177 for the
second. Against double accumulation of the actual FP16 operands, sampled
maxima are 0.0000227 and 0.00000739. The down product changes 2,510,578
of 2,529,280 outputs relative to the 4096-row FP16 result, with maximum
absolute difference 0.000351. This width-dependent rounding is why the
new cutoff needs quality checks; the operation timing alone does not
qualify it. The full test also passes both padded output strides.

## API screen and document answers

The private baseline retains the 1024-row cutoff. The final option-on
candidate selects 480 rows. Both used the same guarded FP16 image encoder,
native NVFP4 pack, 4096 context, FP16 K/V, one request slot, disabled drafting, temperature
zero, seed 42 and a 512-image-token cap. The RTX 8000 limit was 250 W.
Baseline engine SHA-256:
`23721aa25ddbcdc9ce948c8d98cd2e4f74cbcc6aa14c616ba187797895f3fdc6`.
Final option-on engine SHA-256:
`653318456d4afae8410834a7fb7945a755e190395653fa82158d262823d7a3d5`.

Three fixed documents, each with 494 visual rows, ran in baseline,
candidate, candidate, baseline process order. Every process first served
the same 475-row document as a warm-up. The table averages the three
subsequent requests within each process. They all reported zero cached
tokens and returned the same per-document answers.

| Process | Mean engine prompt | Mean complete HTTP wall |
| --- | ---: | ---: |
| Baseline A1 | 973.067 ms | 1.280462 s |
| Candidate B1 | 924.033 ms | 1.234774 s |
| Candidate B2 | 922.533 ms | 1.226959 s |
| Baseline A2 | 972.567 ms | 1.277018 s |

The matched means fall from 972.817 to 923.283 ms of reported prompt
work, and from 1.278740 to 1.230867 s of complete wall time. The latter
is 47.874 ms, or 3.74%, faster. The common warm-up is excluded from those
means. Its prompt times were 1017.8, 1003.4, 1010.3 and 1019.3 ms in
run order. The 480-row option does not apply to its 475 visual rows; the
warm-up spread is retained as a possible startup or clock effect.

A short text control followed the three documents in every process. It
had 29 uncached prompt tokens and generated 64 tokens. All four outputs
match exactly. Reported generation time averages 2167.35 ms for both
builds, or 33.865 ms per token. This checks decode for one short prompt;
it does not cover every output length or concurrent load.

The earlier one-line 480-row candidate ran a full 30-document screen with
a text-only warm-up. Its source differed from the baseline only at the
cutoff, and the final option-on build uses the same FP16 product from that
row count. This was not a 30-item run of the final option-on executable.
All 30 requests reported zero cache reuse. Its answers are byte-identical
to the earlier guarded-FP16-encoder responses, retaining 25/30
case-insensitive exact answers. The candidate averaged 934.393 ms of
reported prompt work and 1.267602 s of complete HTTP wall time. The
earlier encoder run averaged 975.227 ms and 1.316654 s in another
session, so that comparison is a timing screen, not an ABBA result.
Thirty documents do not establish quality across scene text, charts,
photographs or longer text prompts.

The final option-on build compiles for sm_75 and returned HTTP 200 on the
uncached smoke request and all requests in the matched comparison.
The option-off sm_75 build also compiles; its SHA-256 is
`6c4e16e045fecd2b8bdb900655b626160949cd59e5a666d256ddf087434bf754`.
Blackwell compile and runtime were not repeated for this option.

Private evidence contains the exact requests, 30 response pairs, timing
order, source snapshots, build logs, operation output and CUPTI trace.
The 175-entry private host archive has SHA-256
`5b2b2f4c0f4cab048310eb27755cb9e724308c2f3afda27a600599545c5b1304`.
Temporary containers removed themselves, and the original text API
remained healthy. No installed model or service binary was replaced.

## Paired weight conversion screen

The option-on photo trace found 189 NVFP4-to-FP16 weight conversions
costing 192.1 ms of profiled GPU time. A Turing-only kernel variant writes
two adjacent FP16 values per thread to the same scratch buffer. It adds
no persistent weight memory. At the real 17408 x 5120 FFN value count,
the private operation probe found zero bit differences from the existing
converter across 89,128,960 outputs. A double-precision CPU reference
sampled 983,744 outputs, including every scale byte and FP4 code, with
zero maximum absolute and relative error. The transposed FFN matrix has
the same flattened value count and conversion layout.

At the 250 W RTX 8000 limit, the original conversion took 1133.3 us
before and 933.7 us after the variants; the two-value kernel took
687.5 us. Earlier two-value calls ranged from 565.5 to 702.9 us. This
spread may reflect clocks or cache state, which the operation probe did
not isolate. The pair moves 228.4 MB of logical input and output per call,
or about 332 GB/s at 687.5 us; this is not a measured DRAM counter.
Four- and eight-value variants were slower than the pair.
The changed CUDA translation unit compiled alone in about 1.5 s of
reported `nvcc --time` phases.

Two fresh processes then served the same uncached photo, fine-print and
document requests in baseline-then-candidate order. The builds differed
only in the Turing weight-conversion kernel. All answers matched exactly,
and reported output times were unchanged to 0.1 ms.

| Request | Original complete wall | Paired complete wall | Screen gain |
| --- | ---: | ---: | ---: |
| TextVQA photo | 1.519699 s | 1.425550 s | 94.149 ms |
| Fine print | 1.359434 s | 1.285721 s | 73.713 ms |
| DocVQA document | 1.158691 s | 1.085888 s | 72.803 ms |

The mean screen gain is 80.222 ms, or 5.96%. Both post-run GPU clock
samples were 1620 MHz; the candidate's post-run temperature was 0.87 C
higher. This one-pass A/B result does not replace a matched ABBA check
for a default-change decision. The baseline and candidate engine hashes
are `198cd5b03d0471efbce0743c8686c42a170a29f28ebba497896a4b46269e07a2`
and `78c84cb2770b71129a28480e74d7199aee9c220c7e3800db5b245e24ad07b4ad`.
The 25-entry private host evidence archive has SHA-256
`4d69669a4901d165ae13c5181b440aca7cca985cde109f43144934581673aabb`.
The installed engine and original service were not changed.

A short shared-text control used the same two binaries at 250 W. The
uncached 1178-token prompt returned the exact same answer in both builds.
Its complete wall time was 1.977793 s with the original conversion and
1.944296 s with paired conversion, a 33.497-ms one-pass screen gain. A
separate 29-token prompt generated 64 identical tokens; reported output
times were 2166.4 and 2167.8 ms. This checks one long prompt and one
short decode, but it does not cover text prompts in the 480-1023-token
range or prove a decode speed difference. The 15-entry private host text
archive has SHA-256
`cbb5cc3bac19617f7c1f8e993091262a0d491b5020ceea799170a0679157309c`.

The exact combined candidate also answered the frozen ten-image TextVQA
selection once. All restored JPEGs matched their pinned hashes, all
requests reported zero cached tokens and all returned HTTP 200. Nine
answers were byte-identical to the earlier guarded-FP16-encoder run.
One changed only capitalization, from “warning” to “Warning.” The
case-insensitive published-answer diagnostic stays at 8/10; the
approximate consensus diagnostic stays at 7.33/10. This is a quality
screen across sessions, not a speed comparison or the official TextVQA
metric. Its first request was slower than the remaining nine, and model
load took longer than in earlier runs; neither was isolated. The
46-entry private host archive has SHA-256
`b19e0ee67f0b8ee6643150dcf2a8cfa42a11b5b64a354550466d2efc91d986af`.

One existing 494-row DocVQA image and one 525-token text prompt then ran
through the same baseline and paired-conversion binaries, each in a loaded
API process. Both builds used the 480-row option and guarded FP16 encoder.
The requests reported 525 uncached prompt tokens, and each answer matched
between builds. The image answer was `LSE` in both; this one case does not
measure image accuracy. The four HTTP requests returned 200 at a 250 W
GPU limit.

| Request | Original wall | Paired wall | Original prompt | Paired prompt |
| --- | ---: | ---: | ---: | ---: |
| 525-token text | 1.373166 s | 1.320064 s | 930.4 ms | 883.3 ms |
| 494-row image | 1.175898 s | 1.098439 s | 920.3 ms | 847.4 ms |

This baseline-then-candidate screen gives 53.102 ms less complete wall time
on text and 77.459 ms less on the image. Reported generation times changed
by at most 0.2 ms. Both post-run clock samples were 1620 MHz; the candidate
was 0.31 C warmer. The text request was first and the image request second
in both processes, so the result remains subject to startup and order
effects. The private 17-entry archive has SHA-256
`a25d12a335fcefd3e03ab3f8b4993bbab6386ae9855e3926a059588b15193a8f`.
Both temporary containers were removed, and the original API returned 200.

One profiled request on the packed build used the pinned TextVQA photo at
534 uncached prompt tokens. It returned HTTP 200 and the same photo answer
as the earlier option-on trace. The guarded sidecar's final 415
kernels took 68.444 ms; the selected 8,579 engine kernels took 955.527 ms
over a 991.750-ms GPU span. The engine groups were:

| Engine group in traced request | Packed trace | Earlier converter trace |
| --- | ---: | ---: |
| NVFP4 MMQ across traced request | 381.054 ms | 378.395 ms |
| FP16 GEMM | 218.443 ms | 215.308 ms |
| Weight conversion | 117.760 ms | 192.138 ms |
| FP16 activation conversion and output scaling | 31.692 ms | 31.446 ms |
| Stream-K fixups and prefill attention | 15.265 ms | 15.162 ms |
| Other kernels | 191.312 ms | 190.409 ms |

The paired converter removes 74.378 ms from its profiled kernel group;
the total selected engine kernel time falls by 67.331 ms between these
single traces. CUPTI overhead and separate process conditions prevent a
wall-time A/B claim from these totals. The profile request took 1.459692 s
of complete HTTP wall time under tracing at a 250 W limit. The current
trace's dropped-record count was not captured. The private 17-entry trace
archive has SHA-256
`69941b8c9582901ead377b1dd6effd04551423cac95645b11f8bc6b36be51ef7`.
The temporary container was removed and the original API returned 200.

This packed trace predates the current guarded projection route. Its MMQ
total includes 92.670 ms of 8-wide calls after the last FP16 GEMM; those
calls may include decode. The
[current photo trace](turing-vision-projection-qualification.md#current-photo-kernel-screen)
places the largest measured product time in FP16 GEMM.

The installed pack's tensor directory confirms the projection shapes.
On Turing, the native loader converts its NVFP4 planes to GGML blocks in
place before prompt products. A private copy of the existing parity probe
compared the packed FP16 path with MMQ at 494 rows, using random matrices
at five real projection geometries. Both timings include their activation
quantization outside the product and weight conversion inside the FP16
product. Each product had ten warmups and ten CUDA-event calls at 250 W.

| Projection matrix | FP16 product | MMQ product | FP16 change |
| --- | ---: | ---: | ---: |
| 10240 x 5120 | 1512.1 us | 1847.4 us | 18.2% faster |
| 6144 x 5120 | 869.2 us | 1046.7 us | 17.0% faster |
| 5120 x 6144 | 944.9 us | 1133.5 us | 16.6% faster |
| 12288 x 5120 | 1597.2 us | 2301.5 us | 30.6% faster |
| 1024 x 5120 | 209.3 us | 190.2 us | 10.0% slower |

The sampled FP16 outputs differed from MMQ by at most 0.0024443 in
absolute value. Their sampled error against double accumulation of the
actual FP16 operands was at most 0.0000103. Relative differences against
MMQ were large near zero, so this probe cannot establish answer quality.
The first two shapes were also screened with a padded output stride. The
two screens showed timing spread, especially on the 6144 x 5120 shape;
the direction of its gain held in both. The private 11-entry archive has
SHA-256 `db2112b3b3913d0b87be0598274260a9df3e77b9fa6f822a4f536b145d1b45ec`.
The probe used a temporary `--rm` container and left the original API
healthy.

An isolated build then routed those larger projections through the shared
Turing FP16 product, reusing its scratch capacity. The 1,024-row products
remain on MMQ. Two loaded API processes served the same uncached text and
photo requests in baseline-then-candidate order. The text and photo answers
matched exactly; both requests returned HTTP 200 at 250 W.

| Request | Packed converter | Projection candidate | Prompt work, before / after |
| --- | ---: | ---: | ---: |
| 525-token text | 1.337883 s | 1.249357 s | 881.4 / 826.2 ms |
| 534-token TextVQA photo | 1.075106 s | 1.041450 s | 850.2 / 820.8 ms |

The one-pass complete-wall gains are 88.526 ms on text and 33.656 ms on
the photo. Generation times changed by at most 0.4 ms over four or three
tokens. Both post-run clock samples were 1620 MHz, and the candidate was
0.46 C warmer. Model load took 28.2 s for the baseline and 21.3 s for the
candidate, unusually slow and unequal; its cause is unknown. This screen
does not qualify a performance or quality default. The baseline and
candidate engine hashes are `78c84cb2770b71129a28480e74d7199aee9c220c7e3800db5b245e24ad07b4ad`
and `121f8bf90472855cf5e11053870b664a576c10cd995fc1da398763b7fc543e54`.
The private 20-entry archive has SHA-256
`a8e1351b74bd35f3481ac45f939892b610cd11ad8a4fb8c8908de3059799e4df`.
Both temporary containers were removed, and the original API returned 200.

The exact projection candidate then answered the frozen ten-image TextVQA
selection once. All images matched the pinned hashes, all requests returned
200 with zero cached tokens, and nine answers matched the packed baseline
byte-for-byte. Row 24 changed only capitalization, from ` Warning` to
` warning`; the case-insensitive diagnostic stays at 8/10, with the same
approximate consensus of 7.33/10. The private 51-entry archive has SHA-256
`6f03c01a2a13fcf9ec30653a0e9c8220686b02e6bd6aa3aff596439f5ca876ef`.

One loaded projection process also answered the 30 frozen DocVQA requests.
Every image matched its manifest hash, every answer matched the saved FP16
response byte-for-byte, and the case-insensitive exact score stayed 25/30.
All 30 requests returned 200 with zero cached tokens at 250 W. Model load
took 16.1 s; the subsequent requests averaged 1.205359 s of complete wall
time, with no paired speed baseline in this run. The private 130-entry
archive has SHA-256
`45cb063c4d8718cd19a67e0a074d92614e931afa74cc3ae63c1f84989ce500cc`.
Both temporary containers were removed, and the original API returned 200.

The [matched timing and saved BF16 answer comparison](turing-vision-projection-qualification.md)
complete the short qualification
screen. Broader image and KLD quality checks remain required before a default.
The frozen MMStar selection has only one image
above the 480-row cutoff and its image files were removed, so rebuilding
the whole selection would add little evidence about this path. Owner TBD:
Blackwell runtime, Windows and concurrent-request qualification.

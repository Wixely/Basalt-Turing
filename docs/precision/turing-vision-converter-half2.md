# Turing prompt weight conversion with half2

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

The sm_75 NVFP4 prompt path now converts two adjacent weights with one
FP16x2 scale operation. Both weights share a scale block. The change keeps
the existing scratch buffer, launch shape and FP32 GEMM accumulation. It
affects prompt weight conversion for text and image rows; decode kernels,
the vision encoder and the Blackwell path are unchanged.

## Operation and parity

At 250 W on the RTX 8000, the 17,408 x 5,120 conversion produced zero
bit differences from the previous kernel across all 89,128,960 FP16
outputs. A double-precision CPU check sampled 983,744 outputs, including
all scale-byte and FP4-code values, with zero maximum absolute and relative
error. The existing `turing_nvfp4_prompt` target passed on five other
model shapes. Its sampled CPU-reference maximum absolute error ranged
from 1.58e-6 to 1.03e-5; its product output checks passed.

Four warmed A/B/B/A blocks in one CUDA process timed the old conversion
and the half2 conversion on the same buffers. Each block contains 20
measured launches per leg after ten warm-ups. Mean per-call time fell
from 563.206 to 527.494 us, a 35.711 us or 6.34% reduction. The
50,135,040 input and 178,257,920 output bytes correspond to 405.5 and
433.0 GB/s of logical traffic. These are byte-count rates, not DRAM
counters. A 128-thread launch tied the current 256-thread launch after
warm-up; 512 threads were slower. The 256-thread launch remains.

The changed CUDA translation unit's standalone `nvcc --time` phases
totaled 1.707 s. The full sm_75 engine build passed.

## Image requests and decode control

Four fresh processes used candidate / baseline / baseline / candidate
order. Each loaded the same native pack and resident FP16 vision sidecar,
served one excluded warm-up, then an uncached photo and document. Settings
were 512 image tokens, context 4096, FP16 K/V, one request slot, no
drafting and a 250 W power limit. Each process placed 14.0 GiB of weights
on the GPU and 2.4 GiB in RAM. The installed text API remained resident.

| Complete HTTP wall | Candidate B1 | Baseline A1 | Baseline A2 | Candidate B2 | Mean gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Photo | 1.199332 s | 1.211519 s | 1.210704 s | 1.199305 s | 11.793 ms (0.97%) |
| Document | 1.542244 s | 1.552586 s | 1.555000 s | 1.544768 s | 10.287 ms (0.66%) |

All eight answers, prompt and generated token counts matched. Each had
zero cached prompt tokens. Reported image prompt work fell by about 9 ms
on the photo and 11 ms on the document. These two fixtures establish a
small paired gain at this placement, not a gain across all images.

The candidate also matched all ten saved 512-token TextVQA answers
(8/10), three targeted DocVQA answers and a 64-token text response byte
for byte. A single standard `basalt-bench -t conv -r 1 --spec 0` decode
control reported 34.5101 ms/window and 28.977 passes/s for the baseline,
versus 34.5180 ms/window and 28.9704 passes/s for the candidate. Both
generated 1,072 tokens without drafting. This one A/B run shows no
material decode change; it is not a paired decode benchmark.

Baseline and candidate engine SHA-256 values were
`0fea586102f92ae29053fad61f26776161fc68c1b55d105d18ce14da473575b9`
and `af48c6123fb870695d63193928f793201eb88f9e3959592821e0f46bf1468e74`.
The private 74-entry archive has SHA-256
`9e6dc325bd9e022ac5012de4ce4e7b76cd8e37e1e2e45a76e212ac47ba5fc0a5`.
It retains the source pair, exact configuration and request checksums,
raw responses, build and parity output, microbench and decode records.
The remote test source and binary were restored, the temporary containers
were removed, and the installed API returned HTTP 200.

## Two-slot image and document check

The committed half2 converter was also built with the experimental
two-slot image yield window and pooled-state repair. The candidate binary
was `0d460adc3eede1fa7dacb9afdca8085c37fd97392e001a3d3065ad050a8ab0eb`.
The 250 W RTX 8000 test kept the installed text API resident. Each fresh
image process served one excluded warm-up; the second request began 0.4 s
after the first. Both requests returned complete expected answers in each
order, with zero prompt reuse.

| Request order | First HTTP wall | Second HTTP wall | Largest recorded decode gap |
| --- | ---: | ---: | ---: |
| Photo, document | 1.554 s | 2.275 s | 120 ms |
| Document, photo | 2.659 s | 1.978 s | 751 ms |

The reverse-order gap is close to the previous two-slot run's 763 ms.
Its complete response times rose about 0.58 s against that earlier run,
although the photo's reported engine prompt work fell slightly. The
extra delay has not been isolated, so these separate sessions do not
support a speed claim for the combined candidate.

In the reverse-order process, the frozen 30-document slice returned 30
HTTP 200 responses at a mean 1.301 s, ranging from 1.130 to 1.809 s.
Exact case-insensitive, trimmed matching against the saved answers scored
25/30, equal to the prior FP16 baseline. Twenty-eight responses matched
byte for byte. One gained leading whitespace; one changed to another
incorrect answer. All 30 reported zero cached prompt tokens. This small
screen supports answer stability at the tested image cap, with wider
quality and concurrency coverage still pending.

The private evidence archive has SHA-256
`a9a473751a7db3a3d784f239776e1d5f6523559e052e443470775342e3d2f199`.
It retains the configuration, source pair, build log, request responses,
timings and server traces. The test binary and source were restored, the
temporary container was removed, and the installed API returned HTTP 200.

## Direct FP16 scale-bit screen

A short RTX 8000 probe at the 250 W limit replaced the half2 converter's
E4M3-scale-to-float step with an exact FP16 bit calculation. The test
covered the 17,408 x 5,120 and 5,120 x 17,408 FFN shapes at 494 and
1,025 rows, using one output stride. CPU-reference maxima, MMQ comparison
maxima, graph replay, relocation and the extreme-scale check matched the
current half2 converter's recorded results. The candidate probe exited
successfully. The baseline log completed every check, although its exit
status was not captured.

| Product at 494 rows | Current half2 | Direct scale bits |
| --- | ---: | ---: |
| 17,408 x 5,120 | 1,734.861 us | 1,749.226 us |
| 5,120 x 17,408 | 1,950.730 us | 1,946.010 us |

The first shape was 0.83% slower and the second 0.24% faster. At 1,025
rows, the two runs moved by hundreds of microseconds; their separate MMQ
controls moved as well, so those timings do not establish a converter
gain. The candidate was rejected before an API run. The private source,
shortened probe, build logs and raw outputs are in an archive with SHA-256
`45a50bc75bb68af5c178dacf7cea4f1c1c6539583df84cca676026b53be9407b`.
The test source and CUDA file were restored, the test target rebuilt,
and the installed API returned HTTP 200. No temporary container remains.

## Aligned packed-byte load screen

Measured 2026-12-11 at 250 W on the RTX 8000. A probe replaced the two
adjacent byte loads in `weight_pair` with one aligned 16-bit load. The
half2 conversion and product arithmetic stayed the same. Across the real
17,408 x 5,120 FFN weight shape, all 89,128,960 converted FP16 values
matched the current kernel bit for bit. The sampled double-precision CPU
check covered 983,744 values with zero maximum absolute and relative
error. After clock ramp-up, two A/B/B/A blocks measured the current
converter at 525.2 and 522.9 us per call, and the candidate at 521.8 and
517.7 us. That is roughly 435 to 441 GB/s of logical input-plus-output
traffic; the gain is around 3 to 5 us per conversion.

A short existing 494-row product fixture rebuilt with each converter and
passed its CPU, MMQ and width checks on five matrix shapes. Its product
timings do not show a stable improvement: the 10,240 x 5,120 shape took
1,456.474 us with the current converter and 1,453.430 us with the candidate;
the 6,144 x 5,120 shape moved from 844.272 to 871.875 us while its MMQ
control also slowed from 1,033.222 to 1,105.715 us. The 1,024 x 5,120
product and MMQ control both slowed by about 44 us. The fixture used its
pre-existing short test object for both builds, so it checks this kernel
change at five shapes and one row count, not the current full test source.

The saved image trace has 339 conversion launches. Extending the measured
5 us saving to every launch would save under 2 ms per image; smaller shapes
were not measured in the converter probe. No API or quality run was spent
on this inconclusive candidate. The baseline and candidate product-binary
SHA-256 values were
`974e48ee7da4e93823d85e3d21d69979ee1214b0a28392a7f7b5c3bc79f2a65f`
and `7859f198163ebac32aec3d16f1ae4f63c5a71e4e18f829cdbe4e8d1bb7b2450d`.
The private source pair, probe, build logs and raw outputs have archive
SHA-256 `68c8dccfe0bb097b767afda6badbb3c1bf9efb1439c144f01ac5bd81929b02f2`.
The test source and binary were restored, temporary binaries and containers
were removed, and the installed API returned HTTP 200.

Next action, owner agent: use the measured image-stage shape mix to seek a
larger FP16 product gain, then run a paired image request only after a short
operation screen survives timing controls. Owner TBD: Windows and Blackwell
runtime qualification.

## Grid and shared-memory screens

Measured 2026-12-12 at 250 W on the RTX 8000. Two short operation probes
used the current converter source and a synthetic 17,408 x 5,120 matrix.
Each candidate matched all 89,128,960 converted FP16 values bit for bit.
Neither changed the serving engine.

The grid-stride candidate reduced the baseline's 174,080 blocks to a
fixed grid. After the clock ramped, the baseline took about 523 us per
conversion. The largest tested fixed grid, 8,192 blocks, took about
613 us; smaller grids took 645 to 889 us. A separate candidate loaded
each block's packed weights into shared memory before conversion. Its
last A/B/B/A block measured 527/545/545/527 us. Earlier blocks drifted
as the GPU clock rose, so the final block is the useful comparison.

Both candidates were slower. No API run was warranted. The private
source, build logs and raw timings have archive SHA-256
`1e3254937c4548b6264f9df7f3382433141ea1ba62f8e167d7f96c6e8b81686a`.
Probe binaries and temporary containers were removed; the installed
text API returned HTTP 200 and free GPU memory returned to 27,746 MiB.

Next action, owner agent: target the measured image-stage FP16 products
with an operation screen that includes conversion and GEMM. Keep the
512-token default while testing request-level speed and answer quality.

## Wider half2 thread screen

Measured 2026-12-12 on the RTX 8000 at 250 W. A short operation probe
assigned four or eight adjacent weights to each thread, while retaining
the current half2 scale operation. The 17,408 x 5,120 matrix produced
zero mismatches across all 89,128,960 FP16 values for both candidates.
Each A/B/B/A leg timed 30 launches after 20 warm-up launches. The last
two blocks, after the clock ramp, gave these microseconds per matrix:

| Values per thread | Warmed block | Current A1 / A2 | Candidate B1 / B2 |
| ---: | ---: | ---: | ---: |
| 4 | 1 | 527.470 / 522.854 | 827.999 / 828.197 |
| 4 | 2 | 522.923 / 522.827 | 828.246 / 828.379 |
| 8 | 1 | 522.814 / 522.976 | 834.834 / 835.858 |
| 8 | 2 | 522.799 / 522.769 | 835.994 / 835.652 |

The first blocks drifted while clocks rose. The warmed four- and
eight-value layouts were about 58% and 60% slower than the current
two-value layout. Neither merits an image request. The private source,
raw timing and binary hashes have archive SHA-256
`6a029a70ac396f6e72b183b0e35988b7ec1d6bce3ac736836b2ac0b9532a6dee`.
The probe binary and its auto-removing containers were removed; the
installed API returned HTTP 200.

The saved 504-row image trace also assigns 15.559 ms to 363 activation
conversion calls, 32.319 ms to 363 output-scaling calls and 148.380 ms
to 339 weight conversions. Reusing the activation conversion for a gate
and up pair could save only part of its 15.559 ms total. The larger
weight-conversion and FP16 GEMM groups remain the next targets. Next
action, owner agent: screen a product change that can beat the current
conversion-plus-GEMM path by enough to matter to a request. Owner TBD:
broader quality and Windows runtime checks.

## Coalesced multi-pair screen

A second 2026-12-12 probe kept each warp's memory accesses contiguous
while assigning two or four pairs to each thread. Both layouts matched
all 89,128,960 FP16 values of the current kernel. At 250 W, the last
two warmed A/B/B/A blocks measured 554–556 us per conversion for two
pairs and 584–585 us for four. The current one-pair layout took
523–530 us in those blocks. The first two-pair blocks drifted with the
GPU clock; the final blocks still show a loss. The probe did not enter
the serving engine.

Its source, raw timings and binary hashes have private archive SHA-256
`197c74139cab38e430dc47ff31bbdcff7c449d4fbf5680b63ace5e2dd749814a`.
The probe binary and temporary containers were removed, and the
installed API returned HTTP 200. Next action, owner agent: screen a
material FP16 product change. Owner TBD: broader quality and Windows
runtime checks.

## Four activation codes per thread

Measured 2026-12-13 on the Quadro RTX 8000 at 250 W with CUDA 13.0.
The Turing NVFP4 prompt kernel now loads four adjacent signed Q8 codes
from one scale group, computes their shared power-of-two factor once and
stores four FP16 values together. The 64-column alignment requirement
keeps every group within a 32-code scale block. The row maximum,
exponent, weight conversion, GEMM and decode path are unchanged.

### Conversion and parity

The standalone comparison used the kernel from `3b0aabc7b` (A) and the
candidate source blob `55b6aa67c265c8ec0e6a056778227027ec67cddb` (B).
Each leg used 20 warm-ups and 100 timed launches on the same buffers.
The last three blocks below report microseconds per launch. Logical
bandwidth counts 144 input bytes per 128 codes and two output bytes
per value, excluding the row exponents.

| Rows × columns | A1 | B1 | B2 | A2 | Less time | A / B GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 475 × 5,120 | 25.314 | 21.404 | 21.442 | 25.069 | 15.0% | 302 / 355 |
| 494 × 17,408 | 100.413 | 93.675 | 93.575 | 100.288 | 6.7% | 268 / 287 |
| 1,024 × 5,120 | 56.031 | 50.577 | 50.531 | 55.982 | 9.7% | 293 / 324 |

Earlier blocks varied with warm-up. For example, the first 475-row
baseline took 29.8 µs. Every converted half and row exponent matched
the original, including partial 128-column blocks at widths 64 and 192.
Against unrounded double values, maximum absolute and relative conversion
errors were 0.0625 and 0.0004881. The existing NVFP4 product test passed
44 combinations of matrix geometry, stride and row count. The sampled
FP16-input CPU reference gave maximum absolute error 0.000131 and maximum
relative error 0.0000884. CUDA graph replay and relocation matched.

The product test permits differences below 1,024 rows relative to the
4,096-row result. The 5,120-output down projection showed them in both
builds, consistent with a different GEMM reduction at smaller widths.
A separate check hashed all output float bits for both projection shapes
at 32, 128, 256, 475, 494, 504, 512 and 4,096 rows. All 16 hashes
matched across builds at equal widths. Both builds had the same largest
cross-width absolute difference, 0.0003701. Uniform and varied scale
tests covered all signed activation codes and matched the CPU reference
exactly in both builds.

### Two-page request check

The paired builds used the [vision configuration](../../README.md#build-and-settings)
with the 8 GiB FFN cache ceiling, the deployed FP16 encoder and HTTP
handler, one slot, FP16 K/V, 4,096 context, no drafting, 512 image tokens
and media-only checkpoints. Each fresh process warmed up on DocVQA row 89
then answered [rows 2051 and 4058](../architecture/turing-current-comparison.md#vision)
with the same inline requests and greedy settings. The resident text API
remained loaded. The engine rebuild changed only the prompt kernel.

| Run | Row 2051 prompt ms | Row 4058 prompt ms | Row 2051 HTTP ms | Row 4058 HTTP ms |
| --- | ---: | ---: | ---: | ---: |
| A1 | 718.3 | 723.1 | 1,027.724 | 903.223 |
| B1 | 716.5 | 722.7 | 1,031.392 | 902.015 |
| B2 | 716.4 | 722.2 | 1,006.422 | 903.414 |
| A2 | 718.8 | 725.2 | 1,008.555 | 904.892 |

Mean prompt time fell from 721.35 to 719.45 ms (1.90 ms, 0.26%).
The 961.10 and 960.81 ms HTTP means differ by less than the run-to-run
spread. The largest page varied by about 25 ms within B alone while
prompt time varied by 0.1 ms. Neither a user-visible speedup nor a
change to the published llama.cpp comparison follows from this sample.
All eight requests returned HTTP 200, zero cached prompt tokens and the
same two correct answers. The timed requests used 514 and 530 prompt
tokens and generated four and two tokens respectively.

- Baseline engine SHA-256 `fdbb9ea53c590f4501a852a600ab6575d0bcb5781cee9d7859eab30e4509b36b`
- Candidate engine SHA-256 `4722f2c6f29718445adedf4f9814847f0355a1704ee4924ed33abccb8711caf8`
- Private evidence archive SHA-256 `a7312a5f867092977abe93dba52e5c5565d044383d7dfdf12f5bf5ed8a81d85f`

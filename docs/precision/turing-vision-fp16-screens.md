# Turing vision FP16 screens

Status on 2026-12-11: the short screens below do not justify changing the
guarded vision product. The power limit was 250 W. The initial private evidence archive
has SHA-256 `da8459a682c049e52ea1a6cdd1631c3c94a943770a0af2f410e9a8612a6f3343`.

## cuBLAS algorithm screen

The current prompt product calls `cublasGemmEx` with
`CUBLAS_GEMM_ALGO0_TENSOR_OP`, FP16 inputs, FP32 output and a 4 MiB
workspace. A short private CUDA probe used the same call on two real FFN
geometries at 494 tokens. It compared each alternative with the current
algorithm in ABBA order after three warmups per block. The numbers are
microseconds per product, not API latency.

| Shape, output × input | Alternative | Current, first / last | Alternative, first / last | Output versus current |
| --- | --- | ---: | ---: | --- |
| 17,408 × 5,120 | Default tensor | 1312 / 1311 | 1310 / 1312 | Identical |
| 17,408 × 5,120 | Algorithm 1 | 1130 / 1101 | 1109 / 1102 | Identical |
| 17,408 × 5,120 | Algorithm 2 | 1107 / 1108 | 1109 / 1109 | Identical |
| 17,408 × 5,120 | Algorithm 3 | 1109 / 1066 | 2030 / 2024 | Identical |
| 5,120 × 17,408 | Default tensor | 1284 / 1309 | 1285 / 1294 | Identical |
| 5,120 × 17,408 | Algorithm 1 | 1316 / 1315 | 1314 / 1315 | Identical |
| 5,120 × 17,408 | Algorithm 2 | 1309 / 1309 | 1308 / 1309 | Identical |
| 5,120 × 17,408 | Algorithm 3 | 1309 / 1300 | 1666 / 1679 | 2,009,503 values changed; max abs 0.000452 |

The first shape's early blocks drifted by about 200 µs, so the small
differences among default, algorithm 1 and algorithm 2 are unresolved.
Algorithm 3 was slower on both shapes. No algorithm change was retained.
The probe uses generated FP16 arrays; it cannot establish request-level
quality or speed. The 5,120-row trace group may contain other input widths.

A second short probe asked cuBLASLt for up to 16 algorithms at the same
shapes and workspace. Its exact-output 17,408 × 5,120 choices tied or
lost to the current product. At 5,120 × 17,408, the fastest heuristic
ran in 1,247 and 1,254 µs between current-product runs of 1,299 and
1,308 µs. It changed 1,002,559 output values, with maximum absolute
error 0.00000859. The exact-output heuristic tied the current product.
This possible 4% operation gain is too small to justify changed
arithmetic without a request-level gain and quality evidence.

## cuBLASLt prompt-width screen

A later short probe with synthetic FP16 arrays on the RTX 8000 at 250 W
selected the split-K 8 cuBLASLt heuristic for the 5,120 x 17,408 product
at both 494 and 512 prompt rows. The first 494 output rows matched bit
for bit between those widths under both products.
That checks one width pair; it does not establish position invariance
or coverage of other prompt lengths.

| Prompt rows | Current product | Selected cuBLASLt product |
| --- | ---: | ---: |
| 494 | 1,523.309 us | 1,474.763 us |
| 512 | 1,564.672 us | 1,492.435 us |

At 494 rows, 1,002,559 of 2,529,280 FP32 outputs differed from the
current product, with maximum absolute difference 8.58e-6. The saved
image trace groups 126 calls to 5,120-row products, including shapes
other than this one. Even if every call saved the larger measured 72 us,
the total would be under 10 ms per image. That is an optimistic bound,
not an API measurement. The numerical change would need the full quality
gate. No serving change was made from this screen.

The probe source, build output and raw result are in a private archive
with SHA-256
`3625601327dca0c41430393d60263a24878c8d6fe5fc2d632d9529e8fca5689a`.
Its temporary container and binary were removed; the installed API
returned HTTP 200.

## Larger retained-weight cache

A private build raised the cache planning and allocation caps from 4 to
8 GiB. Its first startup failed because the allocation guard still had
the 4 GiB limit. After changing that guard, the 4096-context process
loaded alongside the installed API. It retained 42 matrices (7,140 MiB),
left 2,578 MiB GPU memory free after loading and 2,192 MiB after one
photo request. The K/V pool was 1.17 GiB. The photo returned HTTP 200,
the saved answer ` Dakota Digital`, 534 prompt tokens and zero reuse.
Complete HTTP wall time was 1.673 s for this single request.

That memory cost is too high for the shared host without a measured gain.
This was one unpaired request, so it establishes neither a speed gain nor
a regression. The experiment did not change the installed service. The
private build was restored to the original 4 GiB source and binary;
temporary containers and the copied sidecar were removed. The installed
API returned HTTP 200 with 27,746 MiB GPU memory free afterward.

The earlier [stage screen](turing-vision-stage-checkpoint.md) reconciled
a warmed photo and document. The pooled-state repair was checked in the
[concurrency screen](turing-vision-concurrency.md#pooled-state-isolation-and-repair).
The [tilewise product screen](turing-vision-tile-screen.md) found that a
straightforward fused WMMA layout takes several times longer than full
conversion and cuBLAS.

## Larger workspace and GDN projections

A short cuBLASLt repeat allowed 64 MiB of workspace and requested 32
heuristics on the two FFN shapes above. The returned choices needed at
most 1,088 bytes and added no useful exact-output product. Increasing
workspace alone did not expose a faster FFN algorithm.

At 494 prompt rows, the 6,144 x 5,120 GDN gate's cuBLASLt rank-two
heuristic took 452.016 and 451.781 us between current-product calls of
544.037 and 543.901 us. It changed 29,339 of 3,035,136 FP32 outputs,
with maximum absolute difference 1.19e-7. The trace has 48 gate calls,
so repeating this operation difference would save at most about 4.4 ms
per image. This estimate does not include integration costs or quality.
The 10,240 x 5,120 QKV screen drifted as clocks rose and supports no
speed claim. Warmed `cublasGemmEx` alternatives preserved exact output
but tied the current product on both GDN shapes; its slower gate
algorithm changed 432,998 output values.

## Output-scaling row grid

The saved image-stage trace assigns 32.319 ms to 363 output-scaling
calls. A two-dimensional launch removes per-element row division while
keeping each `scalbnf` operation unchanged. A 250 W operation screen
matched all FP32 outputs on four real shapes. Times in microseconds per
call were:

| Shape, output x input | Current A1 / A2 | Row grid B1 / B2 |
| --- | ---: | ---: |
| 17,408 x 5,120 | 143.624 / 143.421 | 141.687 / 141.672 |
| 5,120 x 17,408 | 45.055 / 44.326 | 43.512 / 43.513 |
| 10,240 x 5,120 | 85.595 / 85.581 | 85.140 / 85.165 |
| 6,144 x 5,120 | 52.419 / 52.242 | 51.905 / 51.930 |

The largest observed difference was about 2 us per call. Even applying
that difference to all 363 traced calls yields less than 1 ms per image.
The row-grid change was rejected before a serving run. The private source
and raw-output archive for these three screens has SHA-256
`944156e1c8aa4cabe730d4b43d4bc8a7ca0582d2c0cb6af9e590316d1ce6f5f3`.
Each probe binary was temporary, its container exited, and the installed
text API returned HTTP 200.

Next action, owner agent: prioritize the remaining image-stage GEMM and
conversion costs using short operation screens before another API run.
Owner TBD: Windows and Blackwell runtime checks.

## FFN tensor-operation algorithm sweep

A short 250 W screen checked cuBLAS tensor-operation algorithms 1 through
15 and the tensor-operation default against the current algorithm 0.
It used both 494-row FFN products, 17,408 x 5,120 and 5,120 x 17,408,
with synthetic FP16 inputs. Every candidate ran. Complete FP32 outputs
were compared with algorithm 0, then warmed calls were timed in ABBA
order. Algorithms 10 through 13 changed outputs on both products; some
other alternatives changed one product. Several choices took two to
five times as long. Exact-output choices tied the current algorithm
within the paired timing drift, so none warranted a serving run.

The private source, compile and run commands, raw results and GPU sample
have SHA-256 `dbbeac258f5fbc8a6df57dd5e97dbb34cb73a6c01ceef8843f72e61e00058eb6`.
The probe executable and its auto-removing container were removed. This
screen covers these two widths and row count; it does not bound other
products or a new kernel. Next action, owner agent: use the image-stage
trace to select the next product or conversion bottleneck for a short
operation check.

## 999-row FFN algorithm check

Measured 2026-12-12 at 250 W after the 1024-cap trace identified 999
image rows. The saved cuBLAS probe above was rerun with 999 rows on the
same two FFN shapes, 4 MiB workspace, FP16 inputs and FP32 output.
Default tensor and tensor-operation algorithms 1, 2 and 3 matched all
outputs from algorithm 0 bit for bit in this synthetic-input check.

| Shape, output x input | Algorithm 0, paired runs | Other, paired runs |
| --- | ---: | ---: |
| 17,408 x 5,120; default tensor | 2,578 / 2,140 us | 2,401 / 2,126 us |
| 17,408 x 5,120; algorithm 1 | 2,154 / 2,151 us | 2,151 / 2,144 us |
| 17,408 x 5,120; algorithm 2 | 2,166 / 2,149 us | 2,169 / 2,153 us |
| 17,408 x 5,120; algorithm 3 | 2,186 / 2,098 us | 4,133 / 4,149 us |
| 5,120 x 17,408; default tensor | 2,452 / 2,451 us | 2,438 / 2,451 us |
| 5,120 x 17,408; algorithm 1 | 2,463 / 2,448 us | 2,462 / 2,455 us |
| 5,120 x 17,408; algorithm 2 | 2,453 / 2,440 us | 2,463 / 2,462 us |
| 5,120 x 17,408; algorithm 3 | 2,463 / 2,463 us | 3,335 / 3,325 us |

The first default-tensor block drifted by 438 us on its algorithm-0
legs, so its apparent gain is inconclusive. The other exact-output
alternatives tied or lost to the current product. No serving change or
full API run followed. The source, build log and raw ABBA timings have
SHA-256 `775102892e5a26e4b86d998c571fc627a295e1a70edd3c885b56c1fc9dbf5636`.
The probe container auto-removed, its binary was deleted, the active
text API returned HTTP 200, and free GPU memory returned to 27,746 MiB.

A cuBLASLt repeat at 999 rows returned three heuristics for the 17,408 x
5,120 product and six for the 5,120 x 17,408 product. The exact-output
choices tied or lost to algorithm 0 after warm-up. The split-K choices
for the second shape changed about 4.06 million of 5.11 million outputs;
their paired times were unstable or slower. No candidate warranted a
request-level quality check. The cuBLASLt source, build log and raw
results have SHA-256
`e0088273f2654e41902043f15d9f96b6d1de6e22d826d05e539d634714f942dc`.
Its binary and auto-removing container were removed; the active API
returned HTTP 200. The [attention query-tile check](turing-vision-attention.md)
then reduced direct sidecar encode time. The later
[converter screens](turing-vision-converter-half2.md#grid-and-shared-memory-screens)
found no faster launch layout.

## 999-row GDN algorithm check

Measured 2026-12-12 at 250 W on the RTX 8000. A short operation probe
used the current FP16-input, FP32-output cuBLAS product with synthetic
inputs at 999 prompt rows. It checked the 10,240 x 5,120 GDN QKV and
6,144 x 5,120 GDN gate shapes that appear 48 times each in the saved
image trace. Default tensor and tensor-operation algorithms 1 and 2
matched algorithm 0 bit for bit at both shapes.

| Shape | Algorithm 0, paired runs | Other exact-output choices |
| --- | ---: | ---: |
| 10,240 x 5,120 | 1,297–1,333 us | 1,295–1,334 us |
| 6,144 x 5,120 | 777–800 us | 777–799 us |

The paired values moved across blocks, and no choice separated from
algorithm 0 consistently. An initial probe accidentally used 494 rows;
its output is retained in the archive but excluded from this 999-row
assessment. No serving change or image request followed. The private
source, build and raw-output archive has SHA-256
`a0617f1adc0dce6cf4ab2d885288666d69ffab70f6d0030a4ea154a6ba0f2567`.
The probe binary and temporary container were removed. The installed
text API returned HTTP 200 and free GPU memory returned to 27,746 MiB.

Next action, owner agent: screen a larger product change only if its
operation timing can beat the current conversion-plus-GEMM path. Owner
TBD: Windows and Blackwell runtime checks.

## Prompt output rescaling screen

Measured 2026-12-12 at 250 W on the RTX 8000. The saved image trace
assigns 31.7 ms at the 512-token cap and 63.5 ms at 1024 to the
post-GEMM output rescaling kernel. A short candidate indexed the output
by row and column, avoiding division of each flat element index. It
matched all FP32 output bits on four measured shapes at 512 and 999
rows. At the 17,408-output shape, paired kernel times were
149.2/146.7/146.6/149.2 us at 512 rows and
288.1/283.5/283.5/288.0 us at 999 rows, in baseline/candidate/
candidate/baseline order. The other three shapes saved about 1–3 us
per call.

The current `turing_nvfp4_prompt` target compiled and passed with the
candidate on four matrix and stride cases. It covered 44 prompt-width
checks, relocation, graph replay, sampled CPU references and extreme
values. Eight short-width comparisons changed output because the
existing product switches algorithms there; the test's required
large-width checks remained unchanged. A second candidate wrote four
values per thread. It matched the same synthetic outputs but was slower
on the larger shapes.

The trace and operation timings suggest only about 0.5–1 ms per image
for the row-indexed candidate. No request-level run or decode claim
followed, and neither kernel change was retained. The private source,
build, parity and timing archive has SHA-256
`bba8aa07f55d209e0cb4ba21fdda9066eb835c7cd2336bfa2208be7e036d4376`.
All temporary binaries, build trees and containers were removed. The
installed API returned HTTP 200 and free GPU memory returned to
27,746 MiB.

Next action, owner agent: profile the image-stage recurrence and dense
projection kernels for a larger operation gain before another API
comparison.

## Concurrent gate and up products

Measured 2026-12-12 at 250 W on the RTX 8000. A short probe compared
serial gate and up conversion plus FP16 GEMM with separate conversions
and products on two CUDA streams. Each matrix had the real 17,408 x
5,120 shape and 512 prompt rows. Both concurrent products matched their
serial FP32 outputs bit for bit across 8,912,896 values each. The two
paths used the current converter and cuBLAS tensor algorithm, with a
separate scratch buffer, handle and workspace for each concurrent job.

| Warmed ABBA block | Serial A1 / A2 | Concurrent B1 / B2 |
| ---: | ---: | ---: |
| 1 | 3,248.608 / 3,251.451 us | 3,214.309 / 3,268.669 us |
| 2 | 3,231.480 / 3,227.227 us | 3,202.066 / 3,240.240 us |
| 3 | 3,233.064 / 3,212.707 us | 3,264.986 / 3,223.603 us |
| 4 | 3,273.960 / 3,236.557 us | 3,292.520 / 3,246.523 us |

Each leg averaged 12 GPU-event timings after eight warm-ups. An earlier
block fell from about 3.9 to 3.2 ms as the GPU clock rose, so it is
excluded above. The warmed concurrent path tied the serial path within
the observed spread. Extra streams and scratch therefore have no
measured benefit for this pair, and no serving change or image run
followed. The private source and raw output archive has SHA-256
`8e9cd8623734ea8158a913992c7e0f299d04035b8ece5f078953d8fb3fc2afc0`.
Its binary and auto-removing containers were removed, and the installed
text API returned HTTP 200.

Next action, owner agent: look for a product change with a material
operation gain before another request-level comparison. Owner TBD:
broader quality and Windows runtime checks.

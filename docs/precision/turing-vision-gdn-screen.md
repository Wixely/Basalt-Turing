# Turing vision GDN block screen

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

The [image-stage trace](turing-vision-stage-map.md) assigns 31.925 ms to
48 GDN recurrence calls on a 504-row photo. A private variant put two
32-column stripes in each CUDA block instead of one, halving the block
count while preserving each stripe's arithmetic. The existing Turing
prompt parity test passed for both builds, and its complete printed
results matched byte for byte, including CPU-double error checks at
multiple head counts and prompt lengths.

Both builds ran on the RTX 8000 at 250 W with the installed text API
resident. The existing test's warmed CUDA-event medians were measured
in baseline, candidate, candidate, baseline order. Microseconds per
complete GDN prompt call:

| Prompt rows | Baseline A1 / A2 | Two stripes B1 / B2 | Register-bounded B1 / B2 |
| ---: | ---: | ---: | ---: |
| 16 | 50.176 / 51.328 | 66.560 / 67.488 | 53.248 / 53.248 |
| 256 | 532.480 / 527.040 | 919.552 / 909.248 | 591.872 / 594.112 |
| 1024 | 2042.144 / 2020.800 | 3509.952 / 3480.288 | 2263.648 / 2261.312 |

The register-bounded column came from a separate mirrored run. Its
baseline measurements were 49.888/47.168, 542.432/497.696 and
2042.592/1906.880 microseconds at 16, 256 and 1024 rows. The larger
block used 148 registers per thread, versus 128 in the baseline. A
launch bound reduced it to 128 without spills, yet the 256- and
1024-row calls stayed slower. The probe did not include 504 rows;
the 256- and 1024-row results are enough to reject an API check.

No source or serving binary was changed. The private source, commands,
resource reports, parity output, alternating timings and GPU samples
have SHA-256 `85fb5b7c60f4ee44a9f4fdc7cbdf50d23c0d934f8394a44e188f6156d969a369`.
Probe binaries and auto-removing containers were removed; the installed
text API returned HTTP 200 and free GPU memory returned to 27,746 MiB.
Next action, owner agent: focus on the larger measured image-stage
weight-conversion and matrix-product costs.

## Recurrence barrier screen

Measured 2026-12-12 at 250 W on the RTX 8000. A short candidate removed
the final block barrier in each recurrence step. The next step has a
barrier before it can reuse the output tile. The existing prompt parity
fixture passed for both builds, and its complete printed results matched
byte for byte.

| Prompt rows | Baseline A1 / A2 | Candidate B1 / B2 |
| ---: | ---: | ---: |
| 256 | 532.480 / 460.448 us | 547.552 / 457.600 us |
| 1024 | 2042.592 / 1734.400 us | 2031.616 / 1729.888 us |

The paired A/B/B/A process order shows a large clock ramp between the
first and second candidate legs. Against their neighboring baselines,
the 1024-row differences are under 1%, and the 256-row direction
changes. No serving change or image request followed. The private
source, build, parity and timing archive has SHA-256
`1fe3aaf240c51ea62706f3d59b2dbd3abbc8c658e7f1478b9d0a635c35387725`.
Probe binaries and temporary containers were removed. The installed
API returned HTTP 200 and free GPU memory returned to 27,746 MiB.

Next action, owner agent: inspect the dense projection stage before
another GDN kernel change.

## Eight-warp gating projection

Measured 2026-12-12 at 250 W on the RTX 8000. The paired GDN gate and
beta projection now uses eight warps per block instead of four. The
unpaired row-dot projection keeps four. Each warp still computes one
output with the same reduction order. Full gate and beta arrays matched
bit for bit across both builds at 32 and 48 value heads and 128, 256,
512 and 999 rows. The current GDN chain target passed its CPU reference
checks for FP4 and FP8 inputs with both gate activations.

| 48 heads, rows | Baseline A1 / A2 | Candidate B1 / B2 | Mean reduction |
| ---: | ---: | ---: | ---: |
| 128 | 79.947 / 79.955 us | 73.884 / 73.861 us | 7.60% |
| 256 | 158.872 / 159.169 us | 148.325 / 148.373 us | 6.71% |
| 512 | 321.377 / 321.433 us | 295.058 / 294.570 us | 8.27% |
| 999 | 632.688 / 632.631 us | 566.398 / 565.043 us | 10.58% |

These are warmed A/B/B/A process measurements of the complete paired
projection at 5,120 input columns. At 256 rows the candidate's 148.349
us mean corresponds to 1.70 nominal TFLOP/s for its two dot products;
the baseline's 159.021 us corresponds to 1.58 TFLOP/s. The 32-head
cases saved 1.7–7.1%. An earlier screen without the longer warm-up had
a large clock ramp and was excluded from these percentages. The changed
CUDA file compiled in 0.978 s by standalone `nvcc --time`.

Four fresh image processes then ran baseline/candidate/candidate/baseline
with the same native pack, sidecar, 512-token image cap, FP16 K/V,
4096 context, one request slot, no drafting and media-only checkpoints.
Each loaded 14.0 GiB on the GPU and 2.4 GiB in RAM. One warm image was
excluded per process. The document, photo and 64-token text responses
matched across all four legs; every request returned HTTP 200 with zero
prompt reuse.

| Complete HTTP wall | Baseline A1 / A2 | Candidate B1 / B2 |
| --- | ---: | ---: |
| Document | 2,192.730 / 2,194.560 ms | 2,197.036 / 2,197.104 ms |
| Photo | 2,148.279 / 2,145.299 ms | 2,154.134 / 2,145.392 ms |

The candidate's wall means were about 3 ms slower on these two requests.
Engine prompt times were mixed: 802.2/801.7 against 801.2/806.1 ms
for the document, and 796.3/796.6 against 794.7/795.5 ms for the
photo, in baseline against candidate order. This screen establishes a
projection-kernel gain, not an end-to-end image gain. A single standard
`basalt-bench -t conv -r 1 --spec 0` decode control generated 1,072
tokens per build. Baseline and candidate took 34.5231 and 34.5270
ms/window, or 28.9661 and 28.9629 passes/s. That A/B control shows no
material decode change; it is not a paired decode benchmark.

The baseline and candidate engine SHA-256 values were
`8bc122b71d536f8c2d45ddd5d68b10506c861e589120cc3c8634f866f5c44a57`
and `fb5b1502c1d907401c817e20a33963ae1f9b0813186f1dbfbff4ffe765cf338d`.
The private source, build, parity, ABBA, API and decode records have
archive SHA-256
`615fccfed686764b214cc99d261bde553d7d2b9ffff79ea0cc7fd23da203f9a0`.
Temporary builds and containers were removed. The installed text API
returned HTTP 200 and free GPU memory returned to 27,746 MiB.

Next action, owner agent: measure the projection's share of an image
prompt on the final source and check whether its kernel gain appears in
a shorter prompt-only request. Owner TBD: Windows and Blackwell runtime
checks.

## Warp-local load barrier

Measured 2026-12-12 at 250 W on the RTX 8000. A short candidate used
`__syncwarp` after loading each warp's query and key stripe in the GDN
recurrence. The following reduction and output barriers stayed
block-wide. The current prompt parity fixture passed for both builds;
its complete CPU-reference and output logs were byte-identical.

| Warmed process order | Baseline A1 / A2 | Candidate B1 / B2 |
| --- | ---: | ---: |
| First pass, 256 rows | 542.688 / 489.056 us | 486.944 / 478.912 us |
| First pass, 1024 rows | 2043.776 / 1874.752 us | 1833.376 / 1865.728 us |
| Repeated pass, 256 rows | 496.416 / 483.360 us | 488.224 / 498.368 us |
| Repeated pass, 1024 rows | 1905.920 / 1825.280 us | 1868.064 / 1867.200 us |

The first baseline leg included a large clock ramp. The repeated pass
changed direction at 256 rows, and its final baseline leg was fastest
at 1024 rows. This screen does not support a recurrence speed gain, so
the candidate was rejected before an image request. The private source,
build, parity and timing archive has SHA-256
`81d19162bf4065fda7731a2ac9642c05d9765b31a9147dcf3b8fad3f8285a8a6`.
The copied build trees and temporary containers were removed, and the
installed text API returned HTTP 200.

Next action, owner agent: test a change that removes material image
prompt work while preserving the measured answer quality. Owner TBD:
Windows and Blackwell runtime checks.

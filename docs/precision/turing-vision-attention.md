# Turing vision attention query tile

Measured 2026-12-12. Review 2026-12-19. Owner: agent.

The guarded FP16 vision build on sm_75 now assigns 128 queries to each
attention block for the 72-wide heads. Each block uses eight warps and
shares its key and value loads across twice as many queries. The
64-wide heads and Blackwell build retain the 64-query launch. This
changes only the sidecar's attention launch; model serving and native
text decode are unchanged.

## Kernel and parity

The RTX 8000 ran at its 250 W limit. A synthetic FP16 input screen used
the measured image-tower sizes in baseline / candidate / candidate /
baseline order. The complete BF16 attention outputs matched bit for bit
at 100, 1,944 and 3,996 rows. The paired candidate selected the larger
tile at image sizes; the final source uses that tile at every 72-wide
size, keeping one Turing path.

| Patch rows | Baseline A1 / A2 | Candidate B1 / B2 | Paired mean reduction |
| --- | ---: | ---: | ---: |
| 1,944 | 714.342 / 684.102 us | 613.568 / 596.992 us | 93.942 us (13.4%) |
| 3,996 | 2,922.323 / 2,637.395 us | 2,330.842 / 2,391.437 us | 418.720 us (15.1%) |

The candidate's 1,944-row rate was 28.8 TFLOP/s and its 3,996-row rate
was 31.2 TFLOP/s, counting QK and PV products. The baseline rates were
24.9 and 26.5 TFLOP/s by the same count. A final-source check matched
baseline outputs bit for bit at 1, 5, 64, 100, 1,944 and 3,996 rows.
At 100 rows, the larger tile took 13.530 us against 11.283 us for the
baseline. The repository's CUDA parity target passed on the final source,
including sampled double-precision CPU references and query-range
checks for both 72- and 64-wide heads. The changed CUDA file compiled
on sm_75 and sm_120; no Blackwell runtime check was made. Standalone
`nvcc --time` phases totaled 2.198 s for the final sm_75 file.

## Complete image encoding

Two isolated sidecar builds differed only in this attention change.
Each process warmed on a separate image, then encoded the same document
at 512 and 1024 image-token caps. Four processes ran A/B/B/A at 250 W.
Every output embedding file matched byte for byte across all four legs.

| Encoder-reported time | Baseline A1 / A2 | Candidate B1 / B2 | Paired mean reduction |
| --- | ---: | ---: | ---: |
| Warm image, 512 cap | 99 / 98 ms | 96 / 95 ms | 3.0 ms |
| Document, 512 cap | 106 / 105 ms | 103 / 103 ms | 2.5 ms |
| Document, 1024 cap | 204 / 203 ms | 193 / 194 ms | 10.0 ms |

A final-source sidecar then encoded the same document in 104 ms at 512
and 197 ms at 1024. Both output files matched the paired candidate's
embeddings bit for bit. This single run checks the final build and is
excluded from the paired timing table.

The same build pair served an isolated HTTP A/B/B/A control with one
generated token per image and a 64-token text control. All requests
returned HTTP 200 with zero prompt reuse. Document wall times at the
512 cap were 1,030.439 / 1,025.361 / 1,029.690 / 1,021.885 ms in run
order; at 1024 they were 1,588.863 / 1,609.623 / 1,587.023 /
1,586.548 ms. The candidate's first 1024 request spent about 20 ms more
outside the engine timers than the other three legs. These HTTP results
do not establish a request-level speed gain. Engine prompt and decode
timers stayed close across legs, and the 64-token text answer matched.

The private 50-file archive contains source, build and test logs, the
ABBA records, checksums and paired raw embeddings. Its SHA-256 is
`9f6a0bbb5af6ebfb1077480285aa5e6f6bc4d94598dbe1be33625274301d9938`.
The final-source parity, build and embedding records have SHA-256
`966deb86a0baa1fec488f4eccff9a936717a00fa8ec7f102d13f706be447fa22`.
The temporary containers auto-removed. The installed text API returned
HTTP 200 and free GPU memory returned to 27,746 MiB.

The subsequent [converter screens](turing-vision-converter-half2.md#grid-and-shared-memory-screens)
found no faster launch layout. Owner TBD: Blackwell runtime and Windows
build checks.

## Shared-memory load stride screen

Measured 2026-12-12 at 250 W on the RTX 8000. The widened 128-query
kernel has 256 threads, but its shared-memory load loops advance by 128
threads. A short candidate advanced by the actual block width, removing
duplicate writes to the query, key and value tiles. It changed only those
two loop increments. Outputs matched byte for byte at 1, 5, 64, 100,
1,944 and 3,996 rows.

One A/B/B/A process screen gave 1,944-row baseline times of 0.598 and
0.553 ms, against candidate times of 0.620 and 0.602 ms. At 3,996 rows,
the baseline took 2.359 and 2.154 ms, against 2.329 and 2.357 ms.
The final baseline leg ran faster than the preceding legs; the screen
does not establish a speed gain. The candidate was not adopted.
The private source, build, output and timing archive has SHA-256
`911a2764438bd4b9d30cacaef82af013cbdf5a0d864812bc4a00b4a036f4de65`.
Temporary binaries and containers were removed. The installed API
returned HTTP 200 and free GPU memory returned to 27,746 MiB.

Next action, owner agent: seek a larger main-model product gain with a
short operation screen before another request-level comparison.

## Larger query-tile screen

Measured 2026-12-12 at 250 W on the RTX 8000. A 144-query tile fit the
default shared-memory limit; it used 288 threads and advanced its load
loops by the block width. Its outputs matched the saved 128-query
baseline at all six tested row counts. In a short A/B/B/A kernel screen,
the 1,944-row baseline took 0.598/0.598 ms and the candidate took
0.732/0.754 ms. At 3,996 rows, the baseline took 2.317/2.353 ms and
the candidate took 2.708/2.640 ms.

A 256-query tile initially exceeded the default 48 KiB per-block
shared-memory allowance. Moving its query tile to opt-in dynamic shared
memory let it compile and run. It matched the same six saved outputs,
but one kernel run took 0.696 ms at 1,944 rows and 2.764 ms at 3,996
rows, against roughly 0.6 and 2.3 ms for the 128-query baseline. This
single run is enough to reject the candidate, not to estimate a precise
regression. Neither larger tile was adopted.

The private source, build, parity-hash and timing archive has SHA-256
`12eb2c3c341489fb285c1d12d159f12aa71426ac787508a19e6a8f431db6cff7`.
Probe binaries and temporary containers were removed. The installed API
returned HTTP 200 and free GPU memory returned to 27,746 MiB.

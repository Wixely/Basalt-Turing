# Turing attention scheduling screens

Measured 2026-12-10 to 2026-12-11. Review 2026-12-18. Owner: agent.

Two prompt-attention scheduling experiments fail the short performance
screen. The deployed six-warp kernel remains unchanged. Neither candidate
proceeds to full-engine timing or a 256K comparison.

## Method

One RTX 8000, 250 W limit, unlocked clocks, Linux, CUDA 13.0.88, GCC 13.3.0.
The idle API remains resident. Each isolated process uses randomized FP32
queries, FP16 K/V, 24 query heads, four KV heads, width 256, 4096 query rows
and capacity 32768, ending at capacity. One warm-up precedes four
CUDA-event-timed calls. This follows the shortened
[test cadence](turing-prompt-half-256k.md#test-cadence-and-remaining-work).

The frozen production attention object is linked into the baseline probe.
Its source is unchanged between the previous and deployed engine revisions,
`596f8ed77` and `575f2b540`. Source SHA-256, normalized to LF:
`8e8252dfa3a649c8b9a9a17d096f4cb2ed71a9ee2b460763b473ace92e70b3e7`.
Private source copies are compiled and linked separately; production source
and executables remain untouched.

The existing isolated client is reused with capacity reduced from 262144
to 32768. Its output hash covers all 25165824 output floats. Every successful
run below has hash `c8d1b1d6f82e27a8`. This checks one fixture's identity;
broader parity and quality qualification would still be needed for adoption.

## Larger block

Increasing the prompt block from six to nine warps shares each K/V tile
across 144 query rows instead of 96. Each row retains its arithmetic order.

| ABBA run | Configuration | Milliseconds per call | Logical TFLOP/s |
| --- | --- | ---: | ---: |
| A1 | Six warps | 87.761978 | 35.236521 |
| B1 | Nine warps | 607.270813 | 5.092336 |
| B2 | Nine warps | 606.279175 | 5.100665 |
| A2 | Six warps | 81.731583 | 37.836375 |

The larger block is about 7.16 times slower. Its prompt kernel uses 72
registers with 2096/2084 bytes of compiler-reported spill stores/loads and
a 1000-byte stack frame. These static counts do not measure executed
memory traffic. The first baseline pair spreads by 7.12%; the initial
sample is at 1230 MHz and the final sample at 1620 MHz, so clock ramp is
a suspected contributor. That spread cannot explain the candidate's loss.

A follow-up sets an explicit one-block minimum in the launch bounds.
The kernel uses 168 registers, a 360-byte frame and 692/692 spill bytes.
One screen averages 329.172119 ms per call, still far above baseline.
It is rejected without another ABBA sequence. Larger blocks need a
substantial reduction in live state before they merit further timing.

## QK loop order

The second experiment retains six warps and moves the two output-column
tiles outside the head-dimension loop. Each dot product still accumulates
its dimensions in the original order. This private prototype only compiles
for the target; it is not suitable for integration as written.

| ABBA run | Configuration | Milliseconds per call | Logical TFLOP/s |
| --- | --- | ---: | ---: |
| A1 | Existing order | 82.462044 | 37.501214 |
| B1 | Reordered | 85.021881 | 36.372128 |
| B2 | Reordered | 84.729012 | 36.497850 |
| A2 | Existing order | 81.417732 | 37.982227 |

Mean time rises from 81.939888 to 84.875447 ms, 3.58%. Baseline and
candidate pair spreads are 1.27% and 0.35%. The candidate still uses 255
registers, with a 48-byte frame and 76/76 compiler-reported spill bytes.
The loop reorder is rejected.

## Evidence and next work

Standalone compiler-phase sums are 8.051, 8.039 and 8.642 seconds for
the nine-warp, bounded nine-warp and reordered-loop experiments respectively.
Exact commands, private sources, compile output, raw timings, object hashes
and sampled device state are retained outside the repository. Archive SHA-256:
`bbf0e64b9002c4ae15f2acb166e6bfe537c535dd7a1f5e093ad51830a7a15d4f`.
The off-machine copy and all 46 manifest entries verify. Failed source-splice
attempts were corrected before successful compilation and GPU execution.

Temporary containers remove themselves, and temporary objects and probe
executables are removed after the evidence copy verifies. The API remains running throughout;
no model, image or new pack is downloaded. No full-engine or quality-suite
run is warranted for these rejected candidates.

## Local cache addressing

On 2026-12-12 a scratch build specialized the six-warp FP16 stage for
24 query heads and four KV heads. It removed the remote-cache selection
and kept the runtime cell stride. This probe only covers the contiguous
local cache in the existing 32K fixture. It ran at 250 W on the same
RTX 8000, with 4,096 query rows and four timed calls per process.

| Run order | First | Second | Third | Fourth |
| --- | ---: | ---: | ---: | ---: |
| Current / specialized / specialized / current, ms | 89.483 | 83.104 | 83.325 | 81.507 |
| Specialized / current / current / specialized, ms | 83.234 | 81.345 | 81.564 | 83.090 |

The first current run was unusually slow. Clock ramp is possible but
unconfirmed. After a separate 81.773 ms warm-up process, the reversed
sequence put the specialized version 2.1% behind. Every output hash
was `c8d1b1d6f82e27a8`. Both versions used 255 registers. Reported
spill stores and loads rose from 60 bytes each to 68. The change was
discarded. The [verification archive](../precision/turing-q8-verification.md#evidence)
also retains these sources, compiler reports and measurements.

Owner agent. Next check whether shortening the lifetime of the query
fragments reduces spills without extra cache traffic. Retain the 32K
screen before considering a long request.

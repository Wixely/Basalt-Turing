# Turing prompt cost with and without MTP

Measured 2026-12-09. Review 2026-12-16. Owner: agent.

Attention remains the largest 256K prompt cost: 51.20% of GPU time with
MTP off and 52.47% with it on. FFN products take 29.35% and 28.57%.
Most of MTP's extra prompt work is the main model's last layer; the
drafter's own history preparation accounts for only 0.76 seconds.

## Capture and validation

These captures use the same source, frozen executable, NVFP4 pack,
261880-token input and 256-token answer as the
[current-revision MTP comparison](turing-256k-mtp-policy.md). One RTX
8000, 250 W limit, unlocked clocks, FP16 K/V, context 262144, one request,
GPU-resident dense matrices, host embeddings, no experts, vision or
prompt reuse. The idle API is absent and other services are left alone.

An external CUPTI collector records kernel timestamps. Each mode gets
one fresh-process capture. Both report zero dropped records, match all
256 frozen output IDs and pass expected operation counts. There are
64 chunks and 261879 prefix rows in each capture. All selected kernels
are classified, and their intervals do not overlap.

The off capture has 91328 prefix records; on has 93120. Counts include
63 versus 64 FFNs per chunk, 15 versus 16 main attention evaluations,
and 47 versus 48 main Q/K/V products. MTP adds one FC and two K/V
products per chunk. The analyzer also passes the earlier full-context
non-MTP capture as a control.

| Span, seconds | MTP off | MTP on |
|---|---:|---:|
| Internal prefix timer | 771.670 | 803.822 |
| Client request to first token | 771.798 | 803.957 |
| Client total request | 789.801 | 816.923 |
| Selected GPU kernel sum | 771.585 | 803.708 |
| Selected GPU span | 771.660 | 803.812 |
| Uncovered intervals in span | 0.075 | 0.103 |

Traced prefix time exceeds each untraced mode's mean by 0.277% off and
0.144% on. Collector overhead and session drift are not isolated.
These single captures attribute work; use the untraced ABBA comparison
for the MTP setting recommendation.

## Prompt GPU time

Products include their own kernel work. Packing, scales and separately
launched activations remain in the final row. Values sum to selected
kernel time, with rounding.

| Component, seconds | MTP off | MTP on |
|---|---:|---:|
| Attention QK, softmax and PV | 395.037 | 421.672 |
| FFN gate/up products | 152.755 | 155.144 |
| FFN down products | 73.698 | 74.499 |
| GDN QKV, Z and output products | 75.702 | 75.594 |
| GDN gate, recurrence, preparation and output norm | 28.378 | 28.377 |
| Main attention Q/K/V and output products, including fixup | 21.446 | 22.729 |
| MTP FC, K/V and history preparation | 0.000 | 0.761 |
| Other packing, normalization, scales, activations and conversion | 24.570 | 24.932 |

Off: the first 4096-row chunk takes 5.978 seconds of kernels, including
0.093 seconds of attention. The full chunk at position 253952 takes
17.986 seconds, including 12.092 seconds of attention and 5.894 of other
work. On: those chunks take 6.072 and 18.876 seconds, with attention
at 0.100 and 12.899 seconds. Growing history drives the attention cost;
the other per-chunk work stays nearly constant within each mode.

## MTP dependency

| Prompt GPU group, seconds | MTP off | MTP on |
|---|---:|---:|
| Main layers 0-62 | 771.369 | 770.929 |
| Main last layer | 0.216 | 32.018 |
| MTP history | 0.000 | 0.761 |

Without a drafter, the last main layer only needs to write K/V cells.
MTP needs its final hidden rows, so that layer also computes attention,
its output projection and the FFN. The trace measures 31.801 seconds
more work in that layer. The earlier main layers differ by 0.440 seconds
between captures; their code and operation counts are unchanged, so this
difference does not establish an MTP effect.

MTP history itself takes 0.484 seconds for FC, 0.107 for K/V products
and 0.170 for preparation and fixup. Its prompt path already skips
drafter attention, output projection and FFN. Speeding up FC alone has
little effect on the measured total request.

## Attention experiment and next work

A private prototype changes the Turing prompt block from three to six
warps, doubling query rows sharing each K/V tile. The arithmetic order
per query is retained. Blackwell keeps its existing path. Shared memory
stays at 32768 bytes and register use at 255 per thread. The six-warp
block is register-limited to one resident block instead of two
three-warp blocks, leaving the same six-warp theoretical residency.
This is a resource bound, not a measured active-warp counter.

Isolated 4096-row attention ending at capacity 262144, ABBA milliseconds
per call at 250 W: 814.313477, 701.409424, 701.358948, 813.158203.
Each fresh process runs one warm-up and four event-timed calls, with the
restored idle API resident. Mean kernel time falls 13.81%; useful causal
QK+PV rate rises from about 32.18 to 37.33 TFLOP/s. All complete hashes
remain `8276722534b655e4`.

The existing attention parity suite passes, including graph, segmented
and boundary checks. Long prompt and decode hashes remain
`559369ee83285287` and `85c9f4867d13dd69`; long-prompt double-reference
maximum absolute error remains 0.00000625036108 and relative error
0.000625036108 with a 0.01 denominator floor.
Prototype source SHA-256:
`8e8252dfa3a649c8b9a9a17d096f4cb2ed71a9ee2b460763b473ace92e70b3e7`.
These are kernel results, not a measured full-engine gain.

The [integrated six-warp qualification](turing-prefill-six.md) records
the resulting full-request gain and its small single-token decode cost.
Owner agent: reprofile the updated runtime and measure FFN matrix work.
Attention's measured budget here is 395-422 seconds; a 10% reduction
would save roughly 40 seconds if other costs held. FFN products are the
second target, with 226-230 seconds of work. These are work budgets,
not hardware ceilings. Owner TBD: semantic long-context quality and
Windows runtime qualification.

## Evidence

Private `current-256k-profile-*` and `current-prefill-six-*` records retain
collector and analyzer sources, exact commands, raw traces, counters,
kernel resources, parity, telemetry and restoration checks. They share
an evidence archive with the paired MTP timing comparison. The API
configuration, host settings, binary and profile are restored exactly;
temporary containers remove themselves. No shared pruning is used.

The off-machine archive and all 133 manifest entries verify. Archive
SHA-256:
`833caa99c3328227b623b3fa2efb2cabffe550f76d0e8b5fb0dde67badc98a46`.

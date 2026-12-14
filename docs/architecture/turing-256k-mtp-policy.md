# Turing 256K MTP on/off comparison

Measured 2026-12-09. Review 2026-12-16. Owner: agent.

For a 261880-token prompt and 256-token answer, disabling MTP reduces
total request time by 3.45% on the current runtime: 787.59 versus
815.72 seconds. MTP saves 4.99 seconds after the first token but adds
33.12 seconds before it. All four complete greedy outputs match.

## Configuration and provenance

Both settings use source `1c6491374`, including the
[decoded-weight reuse change](turing-decoded-weights.md), and the same
frozen executable SHA-256:
`efc8c41a74440ca36cbdce9300190971fe32b4f7a1a2ad730952d8207abb04d0`.
Only `--spec 1` versus `--spec 3` changes between measurements. The latter
permits two drafts plus the anchor; the existing adaptive policy can
choose fewer rows. Reproducible-policy mode is not enabled.

One RTX 8000, 250 W limit, unlocked clocks, FP16 K/V, context 262144,
one running request and no prompt cache. Dense matrices stay on the GPU;
embeddings stay on the host. There are no expert tiers or vision. The
idle API is absent during measurement, and other services are left alone.

The existing NVFP4 pack has SHA-256
`5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba`.
The pretokenized input, seed 42, temperature zero, normal EOS and stage
client follow the [256K engine comparison](turing-256k-mtp.md).
Input-token SHA-256:
`ce1b87138526dbe2509976da1cf80130c519c6aa3c7255fbb4d33d140c7c0f44`.
Tokenization and fixture construction are outside request timing.

Each fresh process handles one cold request, with filesystem caches
retained and no warm-up. Arguments shared by both modes are
`--max-context 262144 --kv fp16 --max-running 1 --prompt-cache 0`.
No model or container image is downloaded.

## Stage timings

Seconds, in ABBA order. Startup includes container launch through
readiness, polled every 200 ms. Request timing begins afterward.

| Stage | Off A1 | On B1 | On B2 | Off A2 |
|---|---:|---:|---:|---:|
| Startup to ready | 15.734 | 49.243 | 15.945 | 15.539 |
| Request to first token | 768.991 | 802.545 | 803.052 | 770.374 |
| Remaining 255 output tokens | 17.903 | 12.910 | 12.924 | 17.904 |
| Total request | 786.895 | 815.455 | 815.976 | 788.278 |

| Stage | MTP off mean | MTP on mean | On minus off |
|---|---:|---:|---:|
| Request to first token | 769.683 | 802.799 | +33.116 |
| Remaining 255 output tokens | 17.903 | 12.917 | -4.987 |
| Total request | 787.586 | 815.715 | +28.129 |

The internal prefix timers are 768.866, 802.411, 802.918 and 770.215
seconds. They exclude the final prompt token and first selection; the
complete client TTFT above includes both.

Internal decode milliseconds per window are 70.2082, 111.2345, 111.3603
and 70.2106, respectively. Passes per second are 14.2433, 8.9900, 8.9799
and 14.2429. MTP performs more work per window while advancing more
tokens. Both on runs have 116 windows and accept 139 of 177 offered
drafts; both off runs have 255 windows and no drafts.

Total request spread relative to each mean is 0.176% off and 0.064% on.
CPU-only diagnostic compilation overlaps part of A1; no other GPU work
overlaps the measurements. A1 is faster than A2. Residual host
interference is not isolated.
The first on process has an unusually long startup: 48.804 seconds
inside the container versus 15.112-15.514 for the other three. Its cause
is unisolated; host I/O or cache effects are possibilities. Startup is
kept separate from request timing, and this outlier does not establish
an MTP startup penalty.

## Validation and recommendation

Every request reads 261879 prefix rows from 261880 input tokens,
generates 256 tokens, reuses zero tokens and terminates at the length
limit. All four sequences match all 256 frozen FP16 single-token IDs,
including the first `T` record and all subsequent `BT` records.
The canonical output-token SHA-256 is
`e285d42931468131bc0d3af3bb2dd47c97d9740274284e7f080d24c6036241d6`.
This verifies the timing fixture, not long-context semantic accuracy
or a new full quality suite.

Telemetry contains 1622 two-second samples. Peak temperature is 60.19 C
and peak allocation is 34565 MiB. The limit remains 250 W; instantaneous
power readings reach 259.79 W. Busy samples include 1605 and 1620 MHz.
No sample reports software or hardware thermal slowdown. Unlocked
clocks and two processes per mode limit conclusions about smaller gains.

Use MTP off for this near-full-context, short-answer workload. The
256-token answer cannot repay the extra prompt work. The eight-position
admission reserve leaves no room for a substantially longer answer in
this fixture, so a break-even extrapolation is not an operational result.
This measurement does not change the qualified 4K API profile.

The source explains an extra dependency: MTP history needs every final
hidden row, so prefill runs the main model's last attention output and
FFN. Without a drafter, that layer only writes its K/V cells. MTP also
prepares its own history cells, without running drafter attention or its
FFN over the prompt. The [paired traces](turing-256k-current-profile.md)
measure 31.801 seconds of extra last-layer work and 0.761 seconds of
drafter-history preparation.

The [six-warp follow-up](turing-prefill-six.md) records the integrated
attention change. Owner agent: reprofile it and measure FFN matrix work.
Owner TBD: long-context semantic quality, matching chat
reference quality and Windows runtime qualification.

## Evidence

Private `current-256k-mtp-*` records retain the exact driver, client,
input hashes, raw protocol, stage timers, counters, telemetry, token
checks and API restoration checks. Both restoration checks pass with
unchanged Docker configuration, host settings, executable and profile.
Benchmark containers remove themselves; shared pruning is not used.

The off-machine archive and all 133 manifest entries verify. Archive
SHA-256:
`833caa99c3328227b623b3fa2efb2cabffe550f76d0e8b5fb0dde67badc98a46`.
It also contains the paired prompt profile and initial attention experiment.

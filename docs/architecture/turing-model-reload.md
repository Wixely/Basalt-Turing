# Turing model reloads

Measured 2026-12-12. Review 2026-12-19. Owner: agent.

When available host memory exceeds the total file ranges in a GPU load
plan, the Turing loader now uses ordinary reads so the OS can reuse
cached weights. When memory is unknown or insufficient, it keeps the
direct-read preference. Host-only plans and other architectures retain
their previous policy. A loader reuses already-open handles. The OS can
evict the cached pages and no extra model file is created.

## First image after loading

Four fresh, temporary Linux API processes served DocVQA pages 03 and 07
on one Quadro RTX 8000 at 250 W. The idle text API stayed resident.
Each started unloaded, with one slot, 4,096 context, FP16 K/V, no drafts,
the same GPU FP16 image encoder, media-only checkpoints and a 512-token
image budget. Both engines used the [aligned Q8 build](../precision/turing-q8-verification.md)
with the optional 475-row path and FFN cache disabled. Only the loader
changed. The requests used the original local JPEGs, greedy sampling,
seed 42 and up to 64 output tokens.

| Seconds in process order | Direct A1 | Cached B1 | Cached B2 | Direct A2 |
| --- | ---: | ---: | ---: | ---: |
| Server weight load | 17.4 | 4.7 | 3.4 | 16.5 |
| First HTTP answer including load | 24.485 | 11.430 | 9.200 | 22.301 |
| Second HTTP answer | 1.364 | 1.362 | 1.363 | 1.363 |

Mean time to the first complete answer fell from 23.39 to 10.31 s
(55.9%). Both answers matched across processes, with zero prompt
reuse in all eight requests. This measures a cold process with prior
file activity. The file cache was never flushed. The two cached loads
differed by 1.3 s. File residency and storage traffic were uncontrolled.

An earlier text probe forced ordinary reads. The first process took
17 s to become ready and the next three took 4 s each. The 14.4 GiB
GPU share took 14.6, 2.5, 2.4 and 2.4 s respectively. The benefit depends
on how much of the file stays in RAM. No speedup is established for
the first load after reboot or for hosts under memory pressure.

The loader test passed on the GPU, including host and device bytes,
descriptor reads, conversions, errors and progress ordering. Pressure,
Windows and Blackwell runtime tests remain open. The installed vision
service was left unchanged.

## Combined text check

The final binary ran the [earlier MTP prompts](turing-wide-mtp.md#configured-engine-comparison)
using `--spec 4`, FP16 K/V, 4,096 context, one slot, zero prompt reuse,
temperature zero, seed 42 and 256 output tokens per request. One
structured warm-up preceded the four pairs in the order shown. Rates
count 255 tokens after the first token. This was one process, with
no concurrent llama.cpp benchmark.

| Input | First warm tokens/s | Second warm tokens/s | Mean |
| --- | ---: | ---: | ---: |
| Structured, 99 tokens | 72.60 | 72.48 | 72.54 |
| Conversation, 39 tokens | 50.52 | 50.79 | 50.65 |
| Prose, 20 tokens | 49.94 | 47.77 | 48.86 |
| Longer prompt, 1,954 tokens | 49.71 | 50.59 | 50.15 |

The first six continuations matched the 2026-12-08 Sandstone IDs.
The longer ones diverged from that older run at tokens 74 and 85.
Both matched all 256 tokens when replayed with the immediate baseline
`19eb735ea`. The [prompt arithmetic](../precision/turing-prompt-half.md)
changed between those earlier builds. The exact cause of the historical
difference has not been isolated.

The tested binary has SHA-256
`3e2ea9182c18fa0bf864d32dcb76f5dd6e40b88c84b80284cb0d78043ceb8090`.
The private archive of source, drivers, startup logs, image responses,
text IDs and control runs has SHA-256
`856c41955a3b2848dcdc7f971858e6e4f7fe3f6a21f476a357a103915c729517`.

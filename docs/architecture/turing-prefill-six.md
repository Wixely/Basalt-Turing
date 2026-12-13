# Turing six-warp prompt attention

Measured 2026-12-09. Review 2026-12-16. Owner: agent.

Sharing prompt K/V tiles across six warps reduces 256K prefix time by
7.20% and total request time by 7.03% against the previous Sandstone
build. Mean request time falls from 787.86 to 732.47 seconds. The
isolated attention kernel uses 13.81% less time. These comparisons use
the same native weights and FP16 cache.

## Change and provenance

The Turing prompt block covers 96 query/head rows instead of 48. At the
tested 24-query-head, four-KV-head geometry, that is 16 token positions
instead of eight sharing each K/V tile. The per-query MMA, softmax and
PV operation order is retained. Pooled and far-cache interfaces stay
unchanged. Only the Turing `PNW` constant changes, from three to six.

The patch is based on `f700c92a6`; its baseline runtime is the
[decoded-weight build](turing-decoded-weights.md), source `1c6491374`.
Candidate source SHA-256, normalized to LF:
`8e8252dfa3a649c8b9a9a17d096f4cb2ed71a9ee2b460763b473ace92e70b3e7`.
Frozen executable SHA-256 values:

- Baseline: `efc8c41a74440ca36cbdce9300190971fe32b4f7a1a2ad730952d8207abb04d0`.
- Candidate: `56e0c2a51dff4dd6dfd7a64fa2e2739a07866a625304f59b061601f55440bd58`.

The candidate uses the normal CMake kernel target and normal link
command, with a separate frozen output throughout qualification.
The existing NVFP4 pack and fixture follow the
[paired MTP comparison](turing-256k-mtp-policy.md). No model or image is
downloaded. Dense matrices stay on the GPU and embeddings on the host;
there are no expert tiers or vision.

The kernel retains 255 registers per thread, a 48-byte frame and
32768 bytes of dynamic shared memory. The register bound permits one
six-warp block instead of two three-warp blocks, giving the same
six-warp theoretical residency. Actual active warps and cache traffic
were not measured. The unchanged Blackwell path produces byte-identical
baseline and candidate PTX, SHA-256
`05cc87ad45cec9f83828f921585ee43d00cad6d8adbbe41246738d135879fd07`.

The changed translation unit compiles alone in 8.182 seconds of Linux
compiler phases: NVVM 3.569 seconds and ptxas 2.731 seconds. This timed
object does not replace the measured CMake object.

## Kernel parity and timing

The normal build passes all three scoped attention tests: FP16 parity,
INT8 parity and incomplete-cache rejection. They cover CPU-double
references, relocated cache layouts, segmented requests, graphs,
boundaries and long contexts. FP16 boundary-prompt maximum absolute
error is 0.000654439197 and relative error 0.0187452834, using a 0.01
denominator floor. The long-prompt errors remain 0.00000625036108 and
0.000625036108. Frozen long-prompt and decode hashes remain
`559369ee83285287` and `85c9f4867d13dd69`.

A separate comparison serializes every output float from the frozen
baseline source and the actual candidate CMake object at 4096 rows,
capacity 262144. All 25,165,824 floats compare byte for byte: baseline
maximum absolute and relative errors are zero. Both 100663296-byte
buffers have SHA-256
`aab7e9cc952d32ee23dda2af2e4f55c2a0006b48532dbc8758f85e424830ddc6`.

Isolated full-context kernel ABBA milliseconds per call at 250 W:
814.313477, 701.409424, 701.358948, 813.158203. Each fresh process runs
one warm-up and four event-timed calls, with the idle API resident.
Mean time falls 13.81%, from 813.735840 to 701.384186 ms. Useful causal
QK+PV rate rises from about 32.18 to 37.33 TFLOP/s. All complete hashes
remain `8276722534b655e4`. The normal integrated object's separate
check takes 701.347229 ms with the same hash. Contiguous-cache kernel
timings do not substitute for the pooled-cache engine measurements.

## Full 256K request

One RTX 8000, 250 W limit, unlocked clocks, FP16 K/V, context 262144,
one running request, `--spec 1` and prompt cache zero. The idle API is
absent during the four fresh-process requests and restored afterward.
Other applications are left alone. There is no warm-up; filesystem
caches are retained.

Each request receives 261880 pretokenized input tokens and generates
256 tokens at temperature zero, seed 42, normal EOS. Tokenization and
fixture construction are outside request timing. Startup below measures
engine spawn to readiness inside the container; container launch is
excluded. Prefix excludes the final prompt token and first selection;
client TTFT includes both. Seconds, in ABBA order:

| Stage | Baseline A1 | Candidate B1 | Candidate B2 | Baseline A2 |
|---|---:|---:|---:|---:|
| Engine startup | 16.998 | 16.244 | 15.098 | 15.210 |
| Prefix | 769.771 | 714.411 | 714.445 | 769.892 |
| Request to first token | 769.899 | 714.537 | 714.571 | 770.017 |
| Remaining 255 output tokens | 17.903 | 17.899 | 17.926 | 17.903 |
| Total request | 787.802 | 732.437 | 732.498 | 787.920 |

| Stage | Baseline mean | Candidate mean | Candidate change |
|---|---:|---:|---:|
| Prefix | 769.832 | 714.428 | -7.20% |
| Request to first token | 769.958 | 714.554 | -7.20% |
| Remaining 255 output tokens | 17.903 | 17.913 | +0.057% |
| Total request | 787.861 | 732.467 | -7.03% |

Every request has zero reuse, 255 decode windows and length termination.
All four complete 256-token sequences match the frozen FP16 output,
including the first `T` and every `BT` record. Total request spread is
0.0150% for baseline and 0.0083% for candidate. Candidate decode spread
is 0.152%; the small mean decode increase is not isolated from that
variation. Startup spread is larger and is not a performance claim.

Telemetry has 1524 two-second samples, peaks at 60.16 C and 33087 MiB,
and reports 250 W throughout. Instantaneous power reaches 257.57 W.
Busy clocks include 1605 and 1620 MHz. No sample reports software or
hardware thermal slowdown. Two processes per build and one repeated-
document timing fixture limit coverage.

## Short decode and prefill

Four fresh `basalt-bench` processes per mode run ABBA at 250 W with the
idle API resident. They preserve conversation then prefill order:
`--seed 42 -t conv -p 2048 -r 1`, FP16 K/V, context 4096, one running
request and prompt cache zero. The MTP mode adds `--spec 3` and the
existing `--reproducible` fixed-cost policy; single-token mode uses
`--spec 1`. This is the conversation subset, not the full fixture suite.

| Metric | Baseline A1 | Candidate B1 | Candidate B2 | Baseline A2 |
|---|---:|---:|---:|---:|
| MTP ms/window | 54.8307 | 54.8313 | 54.8423 | 54.8867 |
| MTP passes/s | 18.2380 | 18.2377 | 18.2341 | 18.2194 |
| MTP prefill ms | 3279 | 3272 | 3272 | 3276 |
| Single-token ms/window | 34.5273 | 34.5789 | 34.5408 | 34.5298 |
| Single-token passes/s | 28.9626 | 28.9194 | 28.9513 | 28.9605 |
| Single-token prefill ms | 3215 | 3212 | 3212 | 3215 |

Each decode generates 1072 tokens and ends normally. All MTP runs have
466 windows and accept 606 of 896 drafts; single-token runs have 1072
windows and no drafts. Every prefill reads 2110 actual input tokens,
with zero reuse. Mean MTP ms/window falls 0.040%, within its baseline
pair spread. Mean single-token time rises 0.091%, from 34.52855 to
34.55985 ms; both candidates are above both baselines. Its cause is
unisolated. This small measured cost is retained for the long-prompt
gain under the permitted slight tradeoffs.

The short queue has 312 telemetry samples, peak 56.28 C and 34247 MiB,
busy clocks from 1530 to 1620 MHz and a 250 W limit throughout. No sample
reports thermal slowdown. Unlocked clock variation limits attribution
of these small decode differences.

## Quality and serving

Twelve requests across conversation, prose, long and structured prompts
match all 3072 complete greedy IDs against the baseline. The forced
three-row quality bridge matches all 510 serialized rows byte for byte,
SHA-256 `ed90d73243eef48d9bf68f881329a9687c6639564df3383b40fff0ee649a9c1d`.
Against the existing BF16 reference, its mean KLD is 0.0178815, top-1
agreement 93.1373%, PPL 6.06875 and base PPL 6.04681. These are two
chunks, not a new full quality suite. Semantic 256K quality and matching
chat-reference coverage remain unqualified.

The API runs the measured candidate executable. Direct process checksum
and argument checks confirm FP16, context 4096, one running request and
maximum verification width three. Docker Config/HostConfig and profile
checksum match their snapshots. Raw completion, streamed completion and
chat outputs, finish reasons and token counts match the prior runtime.
The previous executable is retained for rollback. Other services and
existing model files are left untouched; containers remove themselves.

Windows CUDA 12.8 compilation passes with diagnostic 221 suppressed and
all other warnings treated as errors, taking 9.140 seconds of compiler
phases. Without that suppression, both baseline and candidate fail with
the same 18 inherited `INFINITY` conversion diagnostics. The normal
unsuppressed Windows build and Windows runtime remain unqualified.

The [matrix follow-up](turing-prefill-matrices.md) refreshes this runtime's
profile and measures a temporary FP16 GEMM prototype. Owner agent:
integrate and qualify that prompt-only candidate. Resolve the inherited
Windows diagnostic before claiming a normal Windows build. Owner TBD:
Windows runtime, semantic long-context
quality and matching chat-reference qualification.

## Evidence

Private `prefill-six-*` records retain source snapshots, exact commands,
normal build and compile timings, full-buffer comparisons, test output,
ABBA records, raw protocols, quality rows, telemetry and deployment
checks. Windows probe logs and the compiled object remain in the local
artifact directory. Model payloads, executable copies and private service
configuration are excluded from the evidence archive.

The off-machine archive and all 203 manifest entries verify. Archive
SHA-256:
`edb80f1e435f1f9da45b7b35f6f1b25e362a66ad49ee4f4ed94036a528df297b`.

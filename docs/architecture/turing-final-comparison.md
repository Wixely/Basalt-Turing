# Turing combined optimization comparison

Measured 2026-12-08. Review 2026-12-15. Owner: agent.

The normal project build combines four-warp NVFP4 products, the eight-wide
FP8 head and direct narrow-window GDN gate reads. It improves measured
warm decode throughput by 12.28% to 12.56% over the starting packing build
and by 12.55% to 14.24% over llama.cpp on these three fixtures. The 20%
target remains unmet. Other contexts, concurrency levels and models have
not been established by this comparison.

## Binary and protocol

Final source: `6946d430`, following `394da4a6` and `27d59bbd`.
Candidate SHA-256:
`66a283812558b8d3f3b4df80098d6d1135797cc842457333126f5e394f2dc44c`.
Starting Sandstone SHA-256:
`6666c5f9acf3b37310c58a588f3739ff30c2317b3d6fd41ee5747f3e84376e0c`.
The candidate was built through the normal project CMake cache and exact
normal link command, with a separate output pathname. It was not rebuilt
or overwritten after measurement. The retained build manifest pins exact
source bytes and the executable.

Both engines use one RTX 8000 at 250 W, unlocked clocks, all dense weights
on the GPU, FP16 K/V, context 4096 and one running request. There are no
expert tiers, drafting or vision. The same earlier idle API remains
resident throughout. Native NVFP4 and llama.cpp Q4_K_M weights differ;
this measures those two engine configurations.

Model, llama.cpp build and immutable image identities follow the
[configuration and provenance](turing-comparison.md#configuration-and-provenance).
The llama.cpp build is 12977, commit `1579b0254`. The native fixture driver
has SHA-256 `ba6ab44e3f965b4e8833d1609b7b1634a68c8d2a537526bd9b6d4f1df9859f05`.

Each fixture runs six fresh processes in this order: llama.cpp, starting
Sandstone, candidate, candidate, starting Sandstone, llama.cpp. Positions
2/3/4/5 form the starting-versus-candidate ABBA comparison; positions
1/3/4/6 counterbalance llama.cpp versus the same candidate runs. Each
process handles three requests, retaining request zero separately and
averaging requests one and two for warm timing. All 54 requests generate
256 tokens. Native reports 255 subsequent decode windows; llama.cpp timing
uses the corresponding 255 inter-token intervals. Input counts match and
llama.cpp reports zero reused prompt tokens in every request.

## Warm decode

Milliseconds for 255 decode windows, in the full six-process order:

| Fixture | L1 | S1 | C1 | C2 | S2 | L2 |
|---|---:|---:|---:|---:|---:|---:|
| Conversation, 39 input tokens | 10042.108 | 9894.000 | 8789.600 | 8794.050 | 9898.300 | 10045.571 |
| Prose, 20 input tokens | 10047.171 | 9893.800 | 8795.500 | 8791.800 | 9895.000 | 10042.606 |
| Long, 1954 input tokens | 10121.267 | 10100.250 | 8991.050 | 8992.600 | 10091.550 | 10118.679 |

| Fixture | llama.cpp steps/s | Starting steps/s | Candidate steps/s | Gain over start | Gain over llama.cpp |
|---|---:|---:|---:|---:|---:|
| Conversation | 25.3887 | 25.7676 | 29.0042 | +12.561% | +14.241% |
| Prose | 25.3860 | 25.7722 | 28.9982 | +12.518% | +14.229% |
| Long | 25.1977 | 25.2578 | 28.3591 | +12.279% | +12.546% |

These are observed differences from two processes per engine per fixture.
The six-process schedule shares candidate runs between comparisons.
Telemetry contains 585 two-second samples, peaks at 54.22 C, and reports
250 W throughout with no sampled software thermal slowdown. Faster changes
than the sampling interval remain outside this coverage.

## Cold first requests

Request-zero decode milliseconds, in the same process order:

| Fixture | L1 | S1 | C1 | C2 | S2 | L2 |
|---|---:|---:|---:|---:|---:|---:|
| Conversation | 18869.452 | 9892.700 | 8784.100 | 8782.200 | 9894.400 | 18814.706 |
| Prose | 19177.715 | 9894.500 | 8782.700 | 8782.300 | 9893.300 | 18660.917 |
| Long | 18929.459 | 10093.000 | 8985.200 | 8987.100 | 10092.700 | 19077.919 |

The large llama.cpp first-use cost remains unexplained. Model loading is
outside these decode timings. Native prefix timing excludes the final
prompt token and first selection, so it is not complete time to first
token. Cold and warm measurements must remain separate.

## Quality and integration

All four GPU suites pass, including the full-size FP8 head, encoding,
alignment and tail checks. The combined normal binary reproduces the
full-quality head candidate's checked 32-token output and all 510 prefix
quality rows. The [head report](turing-head.md) records the full 100-chunk,
25,500-row paired gate, confidence intervals and increased worst-row KLD.
The [GDN report](turing-gdn-weights.md) records strict bitwise parity and
identical Blackwell PTX. Blackwell runtime and Windows execution have not
been verified. Matching chat-reference coverage remains pending.

## Remaining GPU costs

Fresh CUPTI captures of this exact binary report zero dropped records.
All three generated request sequences match uninstrumented runs for each
fixture. The final 128 graph replays contain 708 kernels each, with all
matrix role counts checked. Times are summed GPU kernel ms/step, not
headline request latency.

| Component | Short | Long |
|---|---:|---:|
| FFN gate/up and SwiGLU | 12.822 | 12.821 |
| FFN down and residual | 6.642 | 6.641 |
| GDN QKV, Z and output projections | 7.104 | 7.103 |
| FP8 vocabulary head | 2.695 | 2.695 |
| Attention projections | 2.108 | 2.142 |
| GDN recurrence and output norm | 1.281 | 1.279 |
| RMS normalization and Q8 packing | 1.122 | 1.118 |
| Attention QK, softmax and PV | 0.305 | 1.000 |
| Standalone Q8 packing | 0.179 | 0.178 |
| Attention split merge | 0.054 | 0.106 |
| Attention QK preparation | 0.074 | 0.074 |
| Other, including final RMS | 0.051 | 0.050 |
| Total kernel time | 34.437 | 35.207 |
| Graph span | 34.728 | 35.494 |

FFN products still account for about 56.5% of short-context kernel time;
all matrix products account for about 91%. Attention arithmetic and merge
explain most of the context-dependent increase. These traces rank work;
they do not distinguish memory stalls from instruction throughput or
establish a hardware ceiling.

## Evidence and remaining work

Private raw evidence uses `engine-final-v1-*` for the six-process runs,
`final-profile-v1-*` for traces and checked role analysis, and
`final-normal-*` for build, parity and integration identity. Exact commands,
input and output hashes and telemetry are retained alongside those files.
The off-machine `final-performance-evidence.tar.xz` has SHA-256
`4d4ca119e483231123327ba8f97eb7143ca0d7448acc67b0034940778f0df3ab`.
Its archive checksum and all 588 manifest inputs verify. It includes both
complete paired quality row files, scorer, raw performance and profile
outputs, exact source snapshots and the runtime source patch. Private
container inspection/configuration and executable/model payloads are
excluded. Earlier matrix experiments remain in the linked reports' archives.

Grouping two or four output rows per block preserves all seven checked
matrix geometries' frozen outputs but slows the main matrix cases. These
private `matrix-r12-*` candidates are excluded. Width specialization,
alternative packed layouts and more aggressive recurrence schedules also
fail to give a useful engine gain and remain excluded.

The exact measured executable is now selected in the existing API, with
its actual engine process checksum verified. Health and properties respond;
the 32-token raw and streamed completions match native expected output,
the stream ends with one DONE marker, and the chat arithmetic check returns
4. The immutable image, application settings and full container host
configuration match the previous deployment. The old binary is retained
for rollback. These endpoint checks do not replace chat-reference quality.

Cleanup removes 42 owned rejected executable files and their selected
object/library directories, totaling 1,362,021,272 compiled bytes. The
measured candidate, starting baseline, full-quality reference candidate,
normal build cache and previous API executable remain available. No shared
Docker image, volume or container pruning is performed.

Reaching 20% over the conversation starting baseline would require about
32.340 ms/step, versus the measured 34.478 ms/step: another 2.14 ms/step.
Using the short trace's shares, a 10% reduction in FFN time would save about
5.65% of kernel time if other costs held. This is a work budget, not a
prediction. The existing streaming read probe and matrix microbenchmarks
use different access patterns and cannot establish a universal ceiling.

The [near-limit comparison](turing-context-limit.md) retains a 12.213% gain
over starting Sandstone at 3,830 input tokens, within the same 4096-token
allocation. Owner agent: distinguish matrix memory stalls from instruction
costs before another schedule change. Nsight Compute is absent from the
existing image; no profiling package was installed.
The [256K comparison](turing-256k-comparison.md) measures complete cold
request timing, including TTFT, at 261880 input tokens. Concurrency,
chat quality and Windows verification remain pending, owner TBD.

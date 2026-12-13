# Turing prompt FFN products

Measured 2026-12-10. Review 2026-12-17. Owner: agent.

Temporary FP16 matrix products reduce 2110-token prompt processing time
by 23.03% with three-token MTP and 22.52% without drafting. The available
BF16 diagnostic meets the paired quality criterion, and a 256K request
completes in 647.22 seconds. The changed arithmetic has documented tail
outliers and does not preserve every greedy output. The qualified
candidate is deployed, with the six-warp executable retained for rollback.

## Backend and placement

The dense FFN passes its product purpose to the shared matrix dispatch.
On compute capability 7.5, NVFP4-block gate, up and down products use a
per-model FP16 context for prompt chunks with at least 1024 rows. Other
projections, shorter chunks and decode retain their existing products.
The Blackwell CUDA implementations are unchanged.

Each call decodes one NVFP4 matrix into temporary FP16 weights and the
existing MMQ Q8 codes/scales into FP16 activations. A row's largest scale
sets a power-of-two normalization; an output kernel restores that scale.
Weights decode exactly to FP16. Activation narrowing and GEMM accumulation
change the arithmetic; normalization does not preserve arbitrary dynamic
range within a row. Tensor scaling and residual rounding retain their
existing positions.

`cublasGemmEx` uses transposed FP16 weights, FP16 activations, FP32 output,
`CUBLAS_COMPUTE_32F` and `CUBLAS_GEMM_ALGO0_TENSOR_OP`, with reduced-precision
reductions disabled. The cutoff excludes slower narrow products, which
also produce width-dependent rounding with this algorithm. No user
tuning setting is introduced.

The context reserves one weight matrix, activation rows, row exponents
and a 4 MiB cuBLAS workspace before KV-pool sizing and graph capture.
Qwen3.8-27B needs about 306 MiB of matrix scratch at 4096 rows, excluding
the workspace and cuBLAS runtime overhead. The model owns the handle and
releases it before destroying its streams. Expanded weights are reused
as scratch for the next matrix; no second model pack is stored.

## Short-request ABBA

Linux, one RTX 8000, 250 W limit, unlocked clocks, CUDA 13.0.88,
GCC 13.3.0 and cuBLAS 13.1.1.3. The native Qwen3.8-27B pack has SHA-256
`5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba`.
Dense weights reside on GPU and embeddings on host; there are no expert
tiers or vision. FP16 KV, context 4096, one running request and prompt
cache zero apply throughout. The idle API remains resident. Some CPU-only
compilation overlaps this session, leaving possible host interference.

Baseline runtime source is `596f8ed77`, executable SHA-256
`56e0c2a51dff4dd6dfd7a64fa2e2739a07866a625304f59b061601f55440bd58`.
The candidate patch is based on `bbbe5867a`; the timed v2 executable is
`7e75f2cf33fbdeb61b046600899de6850526c6387435cdd11a0ae06445b656ec`.
The final executable is
`d7fc98d0d305fc9f57486c838799c49e28e63c4f7c9370b8e798e88c76406335`.
Its forward host object and all three new GPU kernel text sections match
v2 byte for byte. Only the context destruction order and a comment differ.

The normal benchmark runs its conversation then requested depth 2048,
which produces 2110 input tokens. Command, using frozen engine paths:

```sh
basalt-bench --model PACK --engine ENGINE --fixtures data/bench \
  --spec SPEC --seed 42 -t conv -p 2048 -r 1 --power-label 250W \
  --logs LOGDIR -o json -- --kv fp16 --max-context 4096 \
  --max-running 1 --prompt-cache 0
```

SPEC is 3 with `--reproducible` after `--` for the MTP comparison, or 1
without that switch. Each mode runs A/B/B/A in the same session.

| Metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| MTP prefix ms | 3270 | 2515 | 2523 | 3275 |
| MTP ms/window | 54.0779 | 54.4105 | 54.5369 | 54.5933 |
| MTP passes/s | 18.4918 | 18.3788 | 18.3362 | 18.3173 |
| No-draft prefix ms | 3214 | 2487 | 2491 | 3211 |
| No-draft ms/window | 34.5229 | 34.5422 | 34.5382 | 34.5562 |
| No-draft passes/s | 28.9663 | 28.9501 | 28.9534 | 28.9384 |

MTP mean prefix time falls from 3272.5 to 2519 ms. Mean decode window
time rises 0.254%, within the baseline pair's 0.949% spread; this does
not establish a decode gain. All four runs produce 1072 tokens in 466
windows, accepting 606 of 896 draft tokens, and stop normally.
Without drafting, mean prefix time falls from 3212.5 to 2489 ms and
mean decode window time rises 0.0019%. All four runs produce 1072 tokens
in 1072 windows. Startup varies from an initial 51 seconds to 14 to 18
seconds later; filesystem caching is a suspected cause and startup is
excluded from the gain.

The short-session telemetry has 224 samples, peaks at 55.16 C and
34565 MiB, and records busy clocks from 1545 to 1620 MHz. Sampled thermal
slowdown is inactive. The GPU power limit remains 250 W.

## Component qualification

The registered `turing_nvfp4_prompt` test passes in 37.29 seconds.
It checks real 17408x5120 and 5120x17408 matrices with contiguous output
and 16-float padding. All 28 cases at selected widths 1024, 1025, 1536,
2048, 3072, 3831 and 4096 match their 4096-row results bitwise.
Row relocation and graph replay also match. Smaller widths are measured
but excluded from production dispatch. Every scale byte and FP4 code,
zero rows and activation exponents of -100 and +100 pass the extreme test.

Ten warmups followed by ten CUDA-event-timed calls, randomized operands,
contiguous output, 4096 rows, idle API resident, 250 W:

| Product | New path, us | MMQ, us | New logical TFLOP/s |
|---|---:|---:|---:|
| Gate/up | 11363.517 | 18991.924 | 64.25 |
| Down | 10738.093 | 18268.973 | 68.00 |

Both unpack kernels and output rescaling are included. These consecutive
component timings are not an ABBA result; use the complete-engine ABBA
above for the performance claim. The earlier unnormalized FP16 operation
prototype's figures are [separate measurements](turing-prefill-matrices.md).

## Full 256K functional run

One fresh final-candidate process receives 261880 pretokenized input IDs
and requests 256 output tokens, temperature zero, seed 42, normal EOS.
FP16 KV, context 262144, one slot, no drafting or prompt reuse, and the
same GPU placement and 250 W limit apply. The owned API is absent during
the run and its exact settings and original binary are restored afterward.

| Stage | Seconds |
|---|---:|
| Engine spawn to ready, excluding container launch | 15.024163 |
| Internal prefix processing | 629.188000 |
| Request to first token | 629.315347 |
| Remaining 255 output tokens, wall time | 17.903486 |
| Complete request | 647.218832 |

The engine reads 261879 prefix rows, reuses zero tokens and runs 255
decode windows, ending at the requested length. Input SHA-256 is
`ce1b87138526dbe2509976da1cf80130c519c6aa3c7255fbb4d33d140c7c0f44`.
Output SHA-256 is
`35f969caed52dd8e4d6b2451c29bca4b4efee34192b8d17b30ff89bad6b7666c`.
The first 103 IDs match the frozen baseline, then generation diverges;
151 aligned IDs differ overall. Both decoded excerpts remain coherent
on a manual spot check. This does not establish semantic long-context
quality. This single run is not an ABBA speed comparison.

All 328 telemetry samples retain the 250 W limit, with no sampled thermal
slowdown. Peaks are 59.12 C and 33407 MiB. No model or image is downloaded.

## Builds and remaining work

See the [precision assessment](../precision/turing-prompt-half.md) for
the BF16 comparison, numerical drift and limits. Component testing covers
the real gate/up and down dimensions, CPU-double references, MMQ comparison,
window widths, row relocation, graph capture, zero rows and scale extremes.

The new CUDA translation unit compiles with warnings treated as errors
on Linux CUDA 13 and Windows CUDA 12.8. Standalone compiler-phase sums
are 1.565 and 2.588 seconds. This does not qualify a complete Windows
engine build or runtime. Blackwell forward and model host sources compile;
model host text matches the baseline, but forward text differs after the
dispatch-signature change. Blackwell runtime and performance remain untested.

Raw completion, streaming completion and chat probes match the previous
API's responses, usage and finish reasons. Streaming terminates normally
and agrees with the raw response. Container settings and profile checksum
are unchanged, and the actual process executable matches the final hash.

The completed [paired 256K MTP comparison](turing-prompt-half-256k.md)
averages 670.84 seconds per request, 11.34% less time than the previous
runtime and 43.62% less than the installed llama.cpp configuration. Its
method and quality limits differ from the earlier non-MTP result above.
Owner agent: continue optimization with targeted checks and short benchmarks,
following that report's test cadence. Full 256K comparisons are reserved for
selected milestones or changes affecting long-context correctness. Owner TBD:
matching chat-reference and semantic long-context qualification, Windows
runtime, concurrency and other model packs.

## Evidence and storage

Private `prompt-half-*` records retain source snapshots, build commands,
compilation timings, ABBA output, quality rows, bootstrap and distribution
analyzers, token IDs, telemetry, numerical checks and deployment validation.
Archive SHA-256:
`d73218b9401582e0ac68ea682adb05a7f918375e756bb8947e9e87453af040ef`.
The off-machine copy and all 263 manifest entries verify. Windows compile
logs and the local repository checks are retained beside that archive.

The archive excludes model payloads, executable copies and private service
settings. Full-vocabulary binary row buffers are removed after their
compact comparisons, hashes and reproduction sources are preserved;
those raw buffers are not in the archive. Duplicate candidate binaries,
private probes and loose object files are removed. Live and rollback
executables, normal build libraries and the BF16 reference remain.
Temporary containers use `--rm --pull never`; only the owned API remains.

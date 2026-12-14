# Turing decode products

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

The NVFP4 window product unrolls four successive reduction iterations per
lane. It preserves their accumulation order and the warp reduction. Other
formats retain the compiler's existing loop selection. The accumulation
body is shared between those compile-time choices.

## Parity

The baseline is `9fb4b74495ed1868c5dfa6e2b428bfa9d1b7580a`.
Baseline and candidate use the same extended test source, including
128-by-192 matrices whose reduction has six warp iterations. This checks
the unrolled loop's remainder in all four formats, alongside the existing
full model geometries, epilogues, prefixes and row relocation checks.

Both builds produce the frozen output fingerprint `18244d968bc5f293`.
The test now requires that fingerprint. Maximum errors against the CPU
double reference are 0.165530141 absolute and 0.000856164384 relative.
The larger relative error comes from the added cases; candidate and
baseline outputs match bit for bit. These synthetic checks do not qualify
real-model quality.

The native engine builds with warnings treated as errors. All 17 component
tests pass in 37.09 seconds. The zero-output and active-FFN production
sessions retain exact CPU-reference logits and the same greedy tokens.
The changed kernel's `nvcc --time` phases total 1.447 seconds with CUDA
13.0 and GCC 13, using C++20, `-O3` and `-arch=sm_75`.

## Matrix microbenchmark

The following ABBA run uses one RTX 8000 at 250 W. Each executable runs
`--bench`, in the recorded order A, B, B, A; A is baseline and B is the
candidate. Times are microseconds per call, with one activation row.

| Format and matrix rows x columns | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| NVFP4 17408 x 5120 | 551.836 | 467.456 | 467.140 | 551.120 |
| NVFP4 5120 x 17408 | 724.736 | 521.472 | 520.960 | 723.848 |
| FP8 17408 x 5120 | 369.828 | 368.412 | 369.412 | 370.340 |
| FP8 5120 x 17408 | 430.368 | 429.064 | 430.648 | 430.312 |
| BF16 17408 x 5120 | 363.572 | 363.520 | 363.628 | 363.264 |
| Q8 planes 17408 x 5120 | 379.924 | 379.836 | 379.892 | 379.864 |

Mean NVFP4 call time falls by 15.3% and 28.0% at these shapes. The
candidate moves 107.3 and 96.2 logical GB/s of weights, respectively.
Other formats remain close to baseline. The generic four-way-unroll
trial slowed some other formats, so only NVFP4 receives that directive.
Disabling their compiler-selected unrolling also regressed performance;
their loops retain the original compiler behavior.

The fixture warms once, rotates two weight copies larger than L2 and
times eight calls with CUDA events. It excludes activation packing.
Clocks are unlocked; GPU temperature ranges from 35.1 to 36.2 C across
this session. These are short synthetic kernel measurements. Real-engine
throughput, quality and comparison against installed Qwen remain pending.

The candidate kernel's SHA-256 is
`2972b98317db0a1c24359ad6724a842f8aa8fc89bae50302a7bf0786a2db6cfe`;
the baseline source hash is
`6467441f209b9cef608a7e57597969b679004a5cd272cedae99a9e89f24c7ddc`.
Raw build, parity, ABBA, compiler-phase and session logs are retained
outside the repository with the candidate revision and source hashes.

The subsequent [real-model check](turing-model.md) confirms identical
32-token streams across the old/new engine ABBA run and an 18.2% reduction
in mean decode time. It also records the remaining gap to installed Qwen.

The subsequent [NVFP4 lookup change](turing-decode-table.md) reduces
dequantization work while preserving these frozen outputs.

Next action, owner agent: improve decode performance and extend quality
coverage. Preserve the existing Qwen weights and leave the deployment's
service state alone.

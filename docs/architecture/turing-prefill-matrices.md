# Turing prompt matrix follow-up

Measured 2026-12-10. Review 2026-12-17. Owner: agent.

Temporary FP16 unpacking followed by cuBLAS GEMM is the strongest candidate
from this pass. At the real FFN dimensions and 4096 prompt rows, including
both unpack kernels, it reduces matrix time by 47.6% for gate/up and 42.1%
for down. Its arithmetic differs from MMQ. The operation measurements
below precede the [prompt-only engine integration](turing-prompt-half.md),
which records its quality checks, deployment status and remaining limits.
This operation pass contains no new llama.cpp comparison.

## Refreshed 256K profile

The engine is revision `596f8ed77`, binary SHA-256
`56e0c2a51dff4dd6dfd7a64fa2e2739a07866a625304f59b061601f55440bd58`.
It uses the same native Qwen3.8-27B NVFP4 pack as the
[six-warp qualification](turing-prefill-six.md), FP16 KV, context 262144,
one slot, no drafting, vision or prompt reuse. Dense matrices reside on
the RTX 8000, embeddings in host RAM; there are no expert tiers.
The power limit is 250 W with unlocked clocks. CUDA 13.0.88, GCC 13.3.0
and driver 620.70.10 are unchanged.

The existing stage client starts a fresh engine process and supplies
261880 fixed token IDs, requesting 256 output tokens with seed 42 and
temperature zero. Startup excludes container launch. The owned API is
absent during the capture and restored afterwards.

| Stage | Seconds |
|---|---:|
| Engine startup | 15.155741 |
| Reported prefix processing | 714.886000 |
| Request to first token | 715.014098 |
| Remaining 255 tokens, wall time | 17.995194 |
| Complete request | 733.009292 |

All 256 output IDs match the frozen FP16 fixture. The engine reports
261879 prefix rows, zero reused tokens and 255 decode windows. CUPTI
drops zero records. The analyzer identifies all 64 chunks and 91328
kernel records, with no overlapping or unclassified kernel time.
Selected kernels total 714.799732 s within a 714.876308 s span; uncovered
time is 0.076576 s.

| Prompt work | Kernel seconds | Share |
|---|---:|---:|
| Attention QK, softmax and PV | 338.539592 | 47.361% |
| FFN gate/up products | 152.632357 | 21.353% |
| FFN down products | 73.619167 | 10.299% |
| GDN QKV, Z and output products | 75.656551 | 10.584% |
| GDN recurrence, preparation and output normalization | 20.306135 | 2.841% |
| Other work | 54.045930 | 7.561% |

FFN products account for 226.251524 s, or 31.652% of selected kernel
time. There are 8064 gate/up calls and 4032 down calls. These prompt
products use MMQ; the preceding decoded-weight reuse change accelerates
the separate generation path.

The traced prefix is 0.0641% above the preceding untraced ABBA mean of
714.428 s. This single capture provides component attribution, not a new
paired speed claim. Two-second telemetry has 368 samples, peaks at
57.78 C and 33097 MiB, and records 1620 MHz at GPU utilization of at
least 90%. Every sample retains the 250 W limit; sampled thermal slowdown
is inactive. CPU-only probe compilation overlapped this diagnostic capture.

## Operation experiments

Private probes use randomized NVFP4 weights and Q8 MMQ activations at
17408x5120 and 5120x17408, with 4096 input rows. The normal MMQ instance,
quantizer and CPU dequantizer are reused. The idle API remains resident.
These are synthetic values at model dimensions, not model quality tests.

Three scheduling experiments fail to establish a gain: narrower prompt
tiles, reducing the block from 256 threads/128 weight rows to 128
threads/64 rows, and removing stream-K scheduling for fully tiled work.
Width 64 is generally slower than width 128; the smaller block's width
128 products take roughly 32 to 34 ms. Fully tiled scheduling also loses.
Within each probe, complete output comparisons across tile widths match
its width-128 result, and cross-layout fingerprints agree.

The baseline wide kernels use 255 registers per thread. Widths 128 and
96 have 56-byte stack frames; width 64 has eight bytes. The scheduling
changes do not resolve the register pressure. Initial single-warmup
measurements show unusually high first observations, so they are retained
as exploratory evidence and excluded from the final comparison below.

The FP16 probe unpacks the NVFP4 block weights and the existing Q8
activation codes/scales into temporary FP16 matrices. It calls
`cublasGemmEx` with transposed weights, FP16 inputs, FP32 output and
`CUBLAS_COMPUTE_32F`, using cuBLAS 13.1.1.3. The existing per-tensor scale
is outside this isolated product, as it is for MMQ.

Every timed phase has 20 warmup calls followed by 20 CUDA-event-timed
calls. Handle creation, allocation, fixture generation and host copies
are outside timing. Both unpack kernels run on every combined call;
the result does not assume retained FP16 weights. Final ABBA order is
MMQ, FP16, FP16, MMQ, in separate processes within the same session.

| Order | Gate/up matrix, us | Down matrix, us |
|---|---:|---:|
| A1 MMQ | 18936.115234 | 18188.107422 |
| B1 FP16 including unpack | 9968.632812 | 10553.946289 |
| B2 FP16 including unpack | 9880.080078 | 10490.016602 |
| A2 MMQ | 18929.892578 | 18176.609375 |
| MMQ mean | 18933.003906 | 18182.358399 |
| FP16 mean | 9924.356445 | 10521.981446 |
| Time reduction | 47.5817% | 42.1308% |

Logical product throughput rises from 38.56 to 73.57 TFLOP/s for gate/up
and from 40.16 to 69.39 TFLOP/s for down, counting unpack time in the FP16
denominator. The raw probe's phase-zero TFLOP/s field is inapplicable to
unpacking and is not used. Candidate pair spreads are 0.8923% and
0.6076%; baseline spreads are 0.0329% and 0.0632%.

The final session's 25 telemetry samples peak at 37.69 C, 249.75 W and
17899 MiB. The limit remains 250 W, busy clocks span 1470 to 1620 MHz,
and sampled thermal slowdown is inactive. Matrix scratch is 210 MiB for
gate/up and 306 MiB for down, excluding cuBLAS workspace and runtime
overhead. No second disk pack or persistent FP16 weight copy is created.

## Numerical limits and next work

Nine sampled outputs per matrix compare against CPU double accumulation
of the actual operands. MMQ maximum absolute errors are 1.32306e-6 and
2.21928e-6. FP16 maximum absolute errors against its FP16 operands are
9.69321e-6 and 5.65499e-5; maximum relative errors with a 0.01 floor are
1.43648e-5 and 1.02596e-5.

Across complete output matrices, FP16 differs from MMQ by at most
0.00257415 and 0.00447461, with relative L2 errors of 0.000184599 and
0.000184783. Maximum floor-relative discrepancies are 21.08% and
32.06%, emphasizing the sensitivity of outputs near zero. These errors
do not establish acceptable language-model quality. Finite randomized
inputs also do not qualify overflow, underflow or extreme scale handling.

The engine follow-up adds row normalization, reusable per-context scratch,
explicit cuBLAS lifetime and a measured width cutoff. Its arithmetic and
quality evidence are separate from this preliminary operation prototype.
The ordinary teacher-forced decode suite alone does not exercise a
4096-row prompt product. Owner TBD: matching chat-reference and semantic
long-context qualification, plus Windows runtime checks.

## Evidence

Private `ffn-prefill-*` records retain source snapshots, commands,
compilation timings, raw CUPTI records, analyzer output, full token IDs,
all exploratory and final measurements, numerical checks, telemetry and
API restoration checks. Final probes have binary SHA-256
`99c940897a71fc9c91fed0500b0b512509f18865e8f6a7d7f5d79c5cae15aa58`
(MMQ) and
`8c5ae01ca5f49bf099595be9e570e55f96da0caad00304ec1d99fd57da9e7b90`
(FP16). Their standalone compiler-phase sums are 4.387 and 4.542 s.

The off-machine archive and all 119 manifest entries verify. Archive SHA-256:
`90110f7a013abab605eb31a8aff0fd73da82710a00b82666afe4b0dc125f8f8d`.
Model payloads, executable copies and private service configurations are
excluded. The live binary and API settings remain unchanged.

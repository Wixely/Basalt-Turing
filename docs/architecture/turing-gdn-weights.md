# Turing recurrent gate weights

Measured 2026-12-08. Review 2026-12-15. Owner: agent.

Narrow split recurrence windows read their alpha/beta weights directly from
the original BF16 rows. Removing the staged weight array reduces reserved
shared storage from 31,040 to 10,592 bytes. A two-iteration gate loop and
four-block launch bound limit register use to 123 per thread in the tested
specialization, without spill loads or stores. The state representation,
gate arithmetic, reduction order and shared interfaces are unchanged.

This selection applies only to sm_75 split windows with maximum width two.
Other windows retain staged weights. Blackwell retains its original launch
attributes and implementation selection.

## Verification

The strict GDN suite passes CPU-reference, state-commit, segmented, prefix,
relocation, graph and Q8 output checks. The checked floating-output hash
remains `11fc5c45a76b47c2`. Maximum absolute CPU-reference errors are
1.23755e-7 for alpha/beta, 2.26074e-7 for output, 2.03995e-8 for committed
state and 2.64775e-7 for segmented output. Large relative errors near zero
remain covered by the absolute error checks. Quantized codes match.

All three generated request sequences match the head-only baseline in the
engine comparison below. The normal combined integration passes all four
GPU suites and reproduces the full-quality candidate's checked 32-token
output and all 510 prefix quality rows. Numerical qualification for the
other selected changes is in the [head report](turing-head.md).

The exact final GDN source and its pre-change backup compile to identical
sm_120 PTX with CUDA 13, using the same source pathname. Both PTX files have
SHA-256 `548f98dc4ed0851b7e9900aa2cde6c79d3f4e4ad40cf1664ad9dea7531c60e81`.
This establishes compiler-output identity, not Blackwell runtime testing.
The selected prototype's translation-unit compiler phases total 17.219 s.

## Performance and provenance

Both builds use one RTX 8000 at 250 W, unlocked clocks, all dense weights
on the GPU, FP16 K/V, context 4096 and one running request. There are no
expert tiers, drafting or vision, and the same idle API remains resident.
Each process handles three requests, retaining the first request separately
and averaging requests two and three for warm timing. Every request
generates 256 tokens and 255 subsequent decode windows.

| Long fixture, 1954 input tokens | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Warm decode ms | 9073.050 | 9000.550 | 9001.950 | 9082.650 |

The measured throughput gain is 0.851% over the head-only prototype.
Normal-build isolated recurrence timings in ABBA order are 22.712, 18.400,
18.448 and 22.604 us/call, with candidate logical read bandwidth 245.983
and 245.343 GB/s. These brief repetitions are diagnostic.

Head-only baseline SHA-256:
`a1ce52bae46c0bdbb932f6fb2e8862afa5b235b8497fb16b49db4847ccb7ca01`.
Measured recurrence candidate:
`12be8a523648a67cf07551cd92343dfdcb4859297a0a13d748e510c47bb65a95`.
The normal combined binary is pinned in the head report.

Raw engine requests and commands use the private evidence prefix
`gdn-r2-u2b4-*`; exact-source PTX checks use `final-blackwell-*` and
`final-review-build.*`. More aggressive launch bounds, smaller shared rows
and deferred loads passed parity but lost performance, so are excluded.

The [combined comparison](turing-final-comparison.md) records the exact
normal-binary measurements, fresh profile and successful API deployment.
Its final evidence archive verifies off-machine. Windows execution and
Blackwell runtime remain unverified, owner TBD.

# Turing 256K prefill profile

Measured 2026-12-08. Review 2026-12-15. Owner: agent.

FP16 attention takes 60.33% of prefill GPU time at 256K. FFN matrix
products take 23.85%. The next optimization target is the Turing FP16
prompt-attention kernel's resource footprint.

## Capture and checks

This profiles the exact binary and fixture from the
[256K comparison](turing-256k-comparison.md): one RTX 8000 at 250 W,
unlocked clocks, FP16 K/V, context 262144, 261880 input tokens and
256 generated tokens. All dense weights are on the GPU, with no expert
tiers, drafting, vision or prompt reuse. The idle API is stopped during
capture and restored afterward; other services are left alone.

The engine SHA-256 remains
`66a283812558b8d3f3b4df80098d6d1135797cc842457333126f5e394f2dc44c`.
An external CUPTI activity collector records kernel timestamps without
changing the engine executable or kernel code. The run reports zero
dropped records and reproduces all 256 untraced output token ids.

Prefix processing takes 948.327 seconds, versus the previous untraced
mean of 947.370 seconds. The 0.10% difference includes session drift and
cannot isolate collector overhead. Complete traced TTFT is 948.455
seconds; subsequent decode is 17.997 seconds for 255 windows.

The analyzer sorts timestamps, begins at the first multi-row embedding
and ends before the first single-row decode embedding. It checks all
64 chunks, 261879 prefix rows, 91328 kernel records and expected per-layer
operation counts. Every kernel is classified and no kernel intervals
overlap. The same analyzer passes the earlier 3829-row control capture.

The native prefix timer excludes the final prompt token and first
selection. Those are outside the table below. Kernel durations sum to
948.241529 seconds inside a 948.317730-second span; uncovered intervals
total 0.076201 seconds. Host dispatch and transfers between these kernels
therefore account for little of the measured span.

## GPU breakdown

Shares are of summed prefill kernel time. Products include their own
kernel work; separately launched scales, packing and activation functions
are counted in the final row.

| Component | Seconds | Share |
|---|---:|---:|
| Attention QK, softmax and PV | 572.061 | 60.33% |
| FFN gate/up products | 152.585 | 16.09% |
| FFN down product | 73.616 | 7.76% |
| GDN QKV, Z and output products | 75.628 | 7.98% |
| GDN gate, recurrence, preparation and output norm | 28.357 | 2.99% |
| Attention Q/K/V and output products, including fixup | 21.425 | 2.26% |
| Packing, normalization, scales, activations, residuals and conversion | 24.569 | 2.59% |

Within this one run, the first 4096-row chunk takes 6.026 seconds of
kernel time: attention is 0.139 seconds and other work 5.887 seconds.
The full chunk starting at position 253952 takes 23.403 seconds:
attention is 17.522 seconds and other work 5.882 seconds. Growing history
changes attention cost while the remaining work stays nearly constant.

In the earlier 4K control capture, attention is 2.14% and FFN products
58.94% of prefill kernel time. That session kept an idle API resident;
its absolute durations do not isolate context alone. The chunk comparison
above uses the same process, placement and allocation throughout.

## Resource pressure and next experiment

The compiled `prompt_f16_kernel` reports 255 registers per thread and a
72-byte stack frame. Its three-warps block uses 96 threads and requests
59136 bytes of dynamic shared memory: 48 query rows and two 32-cell K/V
tiles, each with a padded 264-half stride.

The target device reports 65536 shared-memory bytes and 1024 maximum
threads per SM. Shared memory alone limits this layout to one block per
SM, or three of 32 possible resident warps. This is a 9.375% theoretical
occupancy ceiling, not a measured active-warp counter. The stack frame
does not establish the amount of spill traffic. `nvdisasm` is absent from
the cached image, so instruction-level stack attribution remains open;
no profiling package was installed.

The [compact FP16 layout](turing-prefill-compact.md) records the resulting
kernel and full-engine ABBA validation against this frozen baseline.
Owner agent: profile the integrated candidate's remaining prefill cost
and investigate its resource difference from the isolated prototype.

A 10% reduction in attention time would save 57.2 seconds, versus 22.6
seconds for a 10% reduction in FFN product time, if all other costs held.
These are work budgets for the profiled baseline; measured candidate
results are linked above.

## Evidence and service state

The private `prefill-256k-*` evidence contains raw activity records,
protocol output, collector/analyzer sources, exact commands, hashes,
control results, resource usage, device attributes and telemetry.
The off-machine `prefill-256k-evidence.tar.xz` has SHA-256
`5b768188d1da0d25763f1c6cd241b055558063d5580810de18a41d30ec0e2981`.
Its archive checksum and all 40 input checksums verify. Private service
configuration, model payloads and executables are excluded.

Telemetry contains 489 two-second samples, peaks at 54.78 C and reports
250 W throughout. All samples at 100% GPU utilisation report 1620 MHz.
The original API configuration and host settings are preserved, its
4096-token service is healthy, and all temporary containers are removed.

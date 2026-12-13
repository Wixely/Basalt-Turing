# Turing inference profile

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

Feed-forward matrix products dominate the current RTX 8000 decode path.
Two traces of the selected [FP8 lookup build](turing-decode-fp8.md) place
about 63% of decode GPU kernel time in FFN gate/up and down products.
All NVFP4 products together account for about 92%.

## Method

The engine binary is the unchanged implementation from
`e50a10d33ea4ba83fb6dab954976c171aa1f1059`, SHA-256
`e6a7b8f0ac8e121cc6ab00594a927dd8c8586335f7b73f45d5d7587562a227b1`.
The existing CUDA 13 CUPTI library records concurrent kernel activity
through a temporary native C++ preload collector. No engine source or
deployed service changes are needed. The collector and analyzer compile
with GCC 13, `-Wall -Wextra -Werror`; their sources and raw traces are
retained outside the repository. No profiler installation is made.

Each fresh process runs the verified native pack and five prompt ids from
the [real-model check](turing-model.md), generating 32 tokens greedily:

```sh
LD_PRELOAD=COLLECTOR.so ENGINE --model PACK --tokens-file PROMPT_IDS \
  --spec 1 --max-context 4096 --kv fp16 --max-running 1 --max-new 32
```

The GPU limit remains 250 W, with unlocked clocks. All dense weights stay
in VRAM; there are no expert tiers. The same idle API engine remains
resident. Two-second telemetry peaks at 74.09 C without sampled software
thermal slowdown. Shorter intervals are outside that sampling coverage.

Each trace contains 30 captured decode replays, excluding the two initial
uncaptured windows. Each replay has 612 kernels. Grid dimensions and
execution order identify product roles; the analyzer requires 64 FFN
gate/up, 64 FFN down, 48 GDN output, 16 attention output and one head
per replay. This distinguishes the output products sharing a kernel and
grid shape. CUPTI reports no dropped records. Generated tokens match
between both traces and the earlier uninstrumented run.

## Decode costs

Times are GPU kernel milliseconds per token, summed across all 64 layers.
Shares use the mean kernel total, 84.948 ms, rather than request wall time.

| Component | Run 1 ms | Run 2 ms | Share |
|---|---:|---:|---:|
| FFN gate/up with SwiGLU | 33.098 | 33.229 | 39.0% |
| FFN down with residual addition | 20.588 | 20.604 | 24.2% |
| GDN QKV, Z and output projections | 18.389 | 18.436 | 21.7% |
| Attention Q/K/V and output projections | 5.823 | 5.842 | 6.9% |
| FP8 vocabulary head | 3.757 | 3.773 | 4.4% |
| GDN recurrence and output norm | 1.727 | 1.732 | 2.0% |
| RMS normalization and activation packing | 0.971 | 0.975 | 1.1% |
| Attention arithmetic and QK preparation | 0.463 | 0.464 | 0.5% |
| Embedding and conversion | 0.013 | 0.013 | <0.1% |

Captured kernel totals are 84.828 and 85.068 ms/token. The elapsed interval
from the first replay's first kernel to the last replay's last kernel,
divided by 30, is 85.266 and 85.540 ms/token. Work and gaps outside the
captured kernels occupy about 0.44 and 0.47 ms/token of those intervals.
This includes roughly 0.092 ms/token of uncaptured sampling kernels.
Copies and host work are not individually traced.

The direct CLI reports 2643 and 2652 ms for 31 subsequent decode steps,
with prompt times of 719 and 718 ms. Profiling overhead is not separately
isolated; these traces rank components and do not replace ABBA benchmarks.
The Python API is outside these direct native measurements.

## Short prefill

The four-token prompt chunk has 614.027 and 614.642 ms of GPU kernel time.
The CLI reports 631 and 630 ms for this chunk, including additional work
and first-use overhead outside those kernel durations.

| Component | Run 1 ms/chunk | Run 2 ms/chunk |
|---|---:|---:|
| FFN gate/up with SwiGLU | 237.643 | 237.498 |
| FFN down with residual addition | 168.878 | 168.826 |
| GDN projections | 134.759 | 135.485 |
| Attention projections | 59.035 | 59.094 |
| Normalization and quantization | 11.087 | 11.104 |
| Other prompt kernels | 2.625 | 2.634 |

FFN products account for about 66% of prompt GPU kernel time. Their
63-layer count is expected: `chunk_layers` skips the final layer's FFN
and unneeded attention outputs when no drafter reads its hidden state.
That layer retains its K/V writes. The prompt's last token subsequently
runs through the complete decode window to produce logits.

This tiny prompt does not establish prefill performance at longer lengths.

## Next action

Owner agent: optimize the NVFP4 decode product in
`src/kernels/cuda/turing/window_gemm.cu`, starting with the FFN gate/up
and down calls in `win_ffn` in `src/dense/forward.cpp`. These products
currently decode weights through shared lookups and accumulate with
scalar FP32 FMAs. The prompt uses a separate tensor-core product.
The trace identifies hot kernels; it does not isolate memory stalls,
conversion cost or instruction throughput. A hardware-counter profile
would be needed to distinguish those causes.

Keep frozen parity and repeat complete-engine ABBA for any candidate.
The subsequent [joint gate/up loop](turing-decode-fused.md) passes those
checks and improves the short engine measurements.
The installed llama.cpp engine remains the comparison target. Full
quality and sustained thermal qualification remain pending; owner user,
check cooling and airflow before sustained runs.

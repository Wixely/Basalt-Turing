# Where Sandstone spends decode time on the RTX 8000

Measured 2026-12-12. Review 2026-12-19. Owner agent.

The third draft raised structured throughput by **7.8%** and lowered
conversation throughput by **3.2%**. On the two conversation prompts,
Sandstone computed 45 third drafts, verified 22 and accepted nine.
The live service still allows up to two drafts.

## What changed with depth

These are unprofiled runs of Qwen3.8-27B QUASAR NVFP4. Each rate averages
two prompts across two fresh processes. Window counts cover one pass
through both prompts and repeated exactly. A window includes the anchor,
so `--spec 3` allows two drafts and `--spec 4` allows three.

| Workload | Draft cap | Windows | Mean ms/window | Tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Structured | 2 | 45 | 43.32 | 64.67 |
| Structured | 3 | 35 | 51.66 | 69.74 |
| Conversation | 2 | 55 | 43.35 | 52.86 |
| Conversation | 3 | 51 | 48.29 | 51.19 |

Both workloads generated 126 timed tokens per pass. Saving ten windows
offset the higher cost on structured answers. Saving four on conversation
left the pair about 78 ms slower. The three-draft times come from the
[same-weight comparison](turing-nvfp4-comparison.md). We ran the two-draft
processes later, so this depth comparison has no interleaved order control.

## GPU time per main-model pass

Each column gives mean milliseconds for one CUDA graph replay. Widths
three and four come from the same three-draft trace. The two-draft trace
independently measured 38.30 ms of kernel time across 92 width-three
replays. The one width-two replay in the three-draft trace is too little
to characterize.

| Stage | Plain, 248 replays | Width 3, 23 replays | Width 4, 49 replays |
| --- | ---: | ---: | ---: |
| FFN gate and up, including SwiGLU | 12.81 | 13.20 | 14.75 |
| FFN down | 6.63 | 7.13 | 9.07 |
| Gated DeltaNet projections | 7.07 | 7.48 | 8.32 |
| Attention projections | 2.09 | 2.29 | 2.57 |
| FP8 vocabulary head | 2.69 | 3.63 | 6.11 |
| Recurrent kernels | 1.28 | 1.85 | 2.30 |
| Normalization and quantization | 1.31 | 1.35 | 1.37 |
| Q8 layout split | 0 | 0.66 | 0.67 |
| Attention decode | 0.34 | 0.46 | 0.48 |
| Other kernels | 0.12 | 0.12 | 0.13 |
| **Total kernel time** | **34.33** | **38.18** | **45.76** |
| Gaps within graph | 0.29 | 0.42 | 0.42 |

Draft generation runs separately. Across 228 draft graph replays at the
three-draft cap, each draft cost 1.98 ms in kernels. Q8 matrix products
took 1.15 ms, the reduced vocabulary head 0.72 ms and other kernels
0.11 ms. The two-draft trace averaged 1.98 ms across 184 replays.
Graph times exclude uncaptured passes, host work and time between graphs.

## Ranked experiments

1. **Decide earlier whether to generate draft three.** In
   `src/program/serve/batch_round.cpp`, compare the count requested before
   drafting with the width chosen for the next window. Test a per-request
   cap based on recent acceptance and measured cost, with occasional
   retries. The current policy already prices verification by confidence.
   On conversation it verified 118 of 143 computed drafts. Skipping all
   25 unused drafts at 1.98 ms each would save roughly 50 ms of GPU work
   if everything else stayed equal. That alone would fall short of the
   78 ms difference. Structured answers used all 97 drafts and accepted
   30 of 31 third drafts, so keep that case as a regression check.
2. **Profile the four-row FP8 head.** It accounts for 2.48 ms of the
   7.58 ms increase from width three to four. Compare register use,
   spills and occupancy for both specializations of `fp8_rows_kernel`
   in `window_gemm.cu` before changing the work per warp. This was the
   largest increase for any one stage. The trace cannot explain its cause.
3. **Tune the NVFP4 feed-forward kernels.** Gate/up and down together
   take 56.6% of plain kernel time. Start with the down projection in
   `nvfp4_blocks.cu` for verification, where the fourth row adds 1.94 ms.
   Measure memory throughput before changing the plain path. Eliminating
   every gap inside its graph would save less than 0.3 ms per token.

## First experiment results

On 2026-12-12, revision `b21995db4` improved combined decode throughput
by **2.4%** over `9d177f38b` with both builds set to `--spec 4`. We built
both in the same isolated tree. Each fresh process repeated the four
prompts above and added two 20-token prose prompts, generating 64 tokens
per request. The table shows tokens/s in run order. We also screened
the two-draft baseline and an early prototype between A1 and B1.

| Workload | Baseline A1 | Adaptive B1 | Adaptive B2 | Baseline A2 | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured | 69.62 | 70.74 | 70.76 | 69.30 | +1.9% |
| Conversation | 51.21 | 53.03 | 52.96 | 49.98 | +4.7% |
| Prose | 45.10 | 45.40 | 45.33 | 45.03 | +0.7% |
| Combined | 53.49 | 54.52 | 54.47 | 52.95 | +2.4% |

Workload rows average individual rates. Combined throughput divides
756 timed tokens per build by 14.206 s for A and 13.873 s for B.
A2 needed one extra conversation window, which widened the difference.
Even against A1 alone, B averaged 3.5% faster on conversation. The
two-draft baseline reached 52.80 tokens/s there in one run. The main
benefit is keeping that pace while retaining the structured advantage.

For a lone greedy slot on Turing, the new rule checks acceptance after
four offered drafts. Below 80% cumulative acceptance it requests two
drafts instead of three, allowing another try every 16 windows. These
thresholds are provisional. A long request that changes topic may take
time to recover. The rule only applies to a maximum window of four.
The deployed service still uses the previous binary and two drafts.

A separate CUPTI trace counted 110 computed drafts and 106 verified
on conversation. That leaves four unused, down from 25 in the earlier
trace. All 24 timed outputs from A and B matched token for token.
The original four prompts also matched plain decode. For prose we used
the three-draft baseline as reference. No broader quality claim follows
from this sample. All four CPU header test groups passed.

- Baseline executable SHA-256 `238bb9cb5c24e4ee33ad28a6543d9f3d9993c5e2288abe3aed63c7e3b170b91b`
- Adaptive executable SHA-256 `6cdac02d7eed9f74907530af1fcd858a3e32f3c1a834e7daa1f43e909fe965b6`
- Private experiment archive SHA-256 `7489aa5258b52e670dbef25fda67dea19804d428a276946341c00c8772d48054`

## Second experiment results

On 2026-12-12, revision `47c362826` cut four-row FP8 head time by
**33.2%** and increased combined decode throughput by **1.6%** over
`54fab6178`. Both builds included adaptive drafting. We repeated the
six short prompts above with `--spec 4` in A1, B1, B2, A2 order.

| Tokens/s | Baseline A1 | Updated B1 | Updated B2 | Baseline A2 | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured | 70.62 | 73.28 | 73.11 | 70.36 | +3.84% |
| Conversation | 52.96 | 53.60 | 53.51 | 52.83 | +1.25% |
| Prose | 45.31 | 45.56 | 45.53 | 45.26 | +0.58% |
| Combined | 54.43 | 55.29 | 55.22 | 54.31 | +1.63% |

The two processes per build decoded 756 timed tokens in 13.905 s for A
and 13.682 s for B. All 24 timed outputs matched the same references as
the first experiment. Each process took 35 structured, 54 conversation
and 64 prose windows. The small prose difference needs more samples.

The host now checks for complete groups of eight weights, 8-byte weight
alignment and 16-byte activation alignment. The shared-row kernel can
then use vector loads without testing each element for a partial group.
Other inputs use the existing independent-row kernel. Accumulation order
and precision stay the same.

| FP8 head rows | Baseline ms | Updated ms | Registers per thread A / B | Resident blocks per SM A / B |
| --- | ---: | ---: | ---: | ---: |
| 2 | 3.306 | 3.135 | 49 / 54 | 8 / 8 |
| 3 | 3.910 | 3.498 | 56 / 63 | 8 / 8 |
| 4 | 5.894 | 3.937 | 68 / 70 | 7 / 7 |

These are CUDA event timings on a synthetic 248320 × 5120 matrix with
repeated random weight blocks and row scales. Each width had four timed
groups of 24 calls per build, with four warm-ups per group. The compiler
reported zero spills. CUDA's occupancy API gave the same block limits
for both builds. A separate trial forcing eight blocks at width four
took 4.75 ms, slower than moving the checks to the host.

The default window parity suite and `--f8` passed. The full head hash
remained `30815f4a8d686e73` and the shared-row hash remained
`056cfb02c4b5b03d`. The default suite now checks all four combinations
of aligned and shifted pointers at widths two, three and four.

- Baseline executable SHA-256 `906e13ef85b078d219b1f7b22578fa0a4647c89f6564b6202dfc735bf8e7ec3e`
- Updated executable SHA-256 `ffb4fc61542dac55857875345a90f0654f7e2c5dc1d84dede288c7bb603566c2`
- Private experiment archive SHA-256 `5cba5d276604fe3c4d4edf02a4108cf728c314693ef7282c59cdf9af73c9f839`

The [paired projection experiment](turing-paired-projections.md) measures
the four-row NVFP4 down projection and revisits draft depth on answers
that switch between prose and structured output.

## Original profile checks and evidence

We used the same Quadro RTX 8000 48 GB at 250 W, native pack and executable
as the linked comparison (Sandstone revision `4d10fb148`). Each process
used FP16 KV, context 4096, one running request, prompt cache off,
temperature zero and seed 42. After a structured warm-up, we sent two
99-token prompts and two 39-token prompts. Decode timing excludes the
first of 64 generated tokens. All 20 timed outputs across three CUPTI
traces and two additional unprofiled runs matched the archived Sandstone
plain IDs in full. Logs showed zero prompt reuse. This checks repeatability
on four prompts only. It does not measure accuracy or long-context speed.

CUPTI reported zero dropped records. We matched 64 SwiGLU launches per
main pass to logged widths, accounting for the separate single-row pass
logged last in each request. We counted reduced-head launches between
passes to recover drafts computed before the next width selection.
The private archive contains traces, analysis source, launch scripts,
request logs, IDs and timings. Its SHA-256 is
`743b938a7af0e16589e7295d652a92c04e12c7562dbca90ac3b3f3b8938c90a2`.

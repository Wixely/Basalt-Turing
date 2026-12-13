# Why identical answers can take different verification paths

Measured 2026-12-13. Review 2026-12-20. Owner agent.

The scheduler changed window widths when the same drafts had identical
acceptance probabilities but slightly different estimated costs.
With `--reproducible`, the two runs matched on all 486 logged decisions,
including warm-up. **Keep the current scheduling defaults.** The small
speed gain below applies to the experimental [delayed threshold build](turing-complete-outputs.md#testing-separate-thresholds).

## What changed

The [draft policy](../../src/spec/draft_policy.cpp) estimates tokens per
millisecond for each window width. On the first differing library window
between the two timed runs, after 413 decode tokens, the four-row option
beat three rows by 0.12% in one run and lost by 0.29% in the other.
The two runs saw the same three draft probabilities. The estimated cost
of four rows relative to one shifted from 1.320 to 1.327.

Inventory first diverged between timed runs after 161 decode tokens.
Both later chose three rows at token 518 and finished in 233 passes.
The earlier 242 versus 233 split did not recur. Both fixed-cost runs
chose two rows at 518 and finished in 225 passes. By then the two modes
had already verified different drafts and learned different acceptance
rates. The result cannot be attributed to that one decision.

## RTX 8000 results at 250 W

| Decode tokens/s | Timed A1 | Fixed B1 | Fixed B2 | Timed A2 | Pooled change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Library | 58.10 | 57.70 | 57.59 | 57.86 | −0.57% |
| Inventory | 64.19 | 65.31 | 65.15 | 63.96 | +1.80% |
| Combined | 61.16 | 61.48 | 61.34 | 60.92 | +0.61% |

Both timed runs needed 243 passes for library and both fixed runs needed
244. In a separate single check, the unmodified engine at `749dc476e`
with fixed costs needed 244 passes for library and 232 for inventory.
That check has no paired timed control and cannot establish a speedup
for the current engine.

The four comparisons used one instrumented executable in fresh processes.
Only the B runs added `--reproducible`. Each ran a 64-token structured
warm-up, then library and inventory to stop in that order. The policy
retains observations between requests. We used the Linux Quadro RTX 8000
48 GB, Qwen3.8-27B QUASAR NVFP4, GPU-resident dense matrices, host
embeddings, no experts, greedy sampling, seed 42, a 1,536-token limit
and `--spec 4 --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0`.
Draft logging was on. The instrumented build also logged the proposed
drafts' probabilities, estimated costs and selected width each pass.

Rates divide 630 library and 702 inventory tokens by native decode
seconds, excluding the first token of each answer. Changes pool both
runs per mode. All ten answers matched the archived token IDs. Prompt
reuse was zero. Peak sampled temperature was 52.94 °C with no software
thermal slowdown.

## Where to look next

The timed policy estimated three-row rounds at 43.72 ms on average
and measured 43.64 ms across 452 samples. Four rows averaged 49.01 ms
estimated and 49.02 ms measured across 426 samples. One row averaged
35.91 ms estimated and 38.72 ms measured, but only four samples qualified.
These means exclude each request's first and last decode passes.

At inventory token 518 the last single-row observation was 176 passes
old. After 64 passes the policy falls back to scaling a recent width.
Here it assumed two rows cost 14% more than one. The matched measurements
below test that assumption. A blanket preference for smaller
windows near a tie looks unreliable. In an offline check of 467 matched
decisions, a 0.3% margin increased disagreements from two to four.
A 0.5% margin left one. This calculation holds the recorded histories
fixed and cannot predict whole-answer speed.

## Matched one-row and two-row costs

On 2026-12-13 we measured a **6.56%** increase in round time from one
row to two. Substituting 7% for the 14% fallback saved no passes on the
library answer. We kept the existing scheduler.

We used the same RTX 8000 at 250 W, model, placement and settings as
above, with the current engine at `7d1201c1f`. Each fresh process ran
the standard 64-token warm-up, then 96 tokens each of library and
inventory. A temporary build forced one row or two when a neural draft
was available. It disabled suffix selection for the measured requests.
We matched the starting token offset across all four runs, keeping
offsets 5 through 92 to exclude startup and the last few tokens.
This gave 46 library and 48 inventory positions per run.

| Mean ms per matched pass | One A1 | Two B1 | Two B2 | One A2 |
| --- | ---: | ---: | ---: | ---: |
| Setup and verification | 34.36 | 35.56 | 35.58 | 34.40 |
| Commit, output and drafting | 4.02 | 5.37 | 5.40 | 4.09 |
| Whole round | 38.38 | 40.93 | 40.98 | 38.48 |

Two-row rounds averaged 41.02 ms when the draft was accepted (166
observations) and 40.47 ms when rejected (22 observations). The
difference came almost entirely after verification. The measured
ratio therefore depends in part on the acceptance mix.

## What the corrected estimate changed

We restored normal window selection and tested a temporary change to
the timed four-row policy. When the one-row cost was stale and the
two-row cost recent, the candidate estimated one row as the two-row
cost divided by 1.07. Each process ran the same warm-up and then
generated the complete library answer, with 630 timed tokens.

| Library | Current A1 | Candidate B1 | Candidate B2 | Current A2 |
| --- | ---: | ---: | ---: | ---: |
| Passes | 243 | 243 | 243 | 243 |
| Decode ms | 10,849.5 | 10,878.4 | 10,879.4 | 10,889.3 |
| Tokens/s | 58.07 | 57.91 | 57.91 | 57.85 |

At offset 272 the candidate verified three rows instead of one. At
604 it verified two instead of one. Both passes emitted one token in
every run. Together they cost an extra 5.8 ms per answer on average.
Pooled throughput moved from 57.96 to 57.91 tokens/s (−0.09%), within
run-to-run variation. All eight short outputs and four complete answers
matched the archived token IDs for their lengths. Prompt reuse was zero,
peak sampled temperature was 49.56 °C and no sample showed thermal slowdown.

The [fused gate and up follow-up](turing-swiglu-rows.md) measured
widths two through four. These projections took the most
GPU time in the [earlier stage profile](turing-decode-stages.md#gpu-time-per-main-model-pass).
The [paired projection change](turing-paired-projections.md) left fused
SwiGLU unchanged.

## Evidence

The separate calibration archive includes both experimental patches,
clients, input and output IDs, build logs, scripts, GPU samples and
window timings.

- Forced-width executable SHA-256 `6508779108d0e38405c524fcc7891ebcd0669ebae18feab99d9d1765dce9dbd4`
- Baseline SHA-256 `bc33be722b5eb9c89316851ae8b4e5189e65a676c9b70d09fd1550f4eb25ba41`
- Candidate SHA-256 `7e3176eabd3c4d064ca23e7504e2e4fae8bc6cb1484551fe2ef5fe1d584a3b29`
- Calibration archive SHA-256 `a1e904363877be598ce7e621a77d8bb719d0bed3f68b637ccd7ad1aaf90e3c60`

The private archive contains the delayed threshold patch against
`749dc476e`, tracing code, client, input and output IDs, build logs,
launch scripts, per-pass data, GPU samples and analysis.

- Traced executable SHA-256 `a9cc1aa283a87e413989f3090f2db53e2e03e4f3813f1b30ab9659edec901e16`
- Unmodified executable SHA-256 `a70d6a37103af74269aa517175beb7f38345f907b65e9a009e9c7073c4d0e3fa`
- Archive SHA-256 `64050197fe841a916cf57785b6cb53d2e0810b162448fdd36c43718e07cc0690`

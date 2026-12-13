# Draft recovery on complete code and JSON answers

Measured 2026-12-13. Review 2026-12-20. Owner agent.

Retrying a third draft after four fully accepted windows helped the
library JSON answer but slowed the inventory answer. Across four prompts
the current build took 244 ms longer over two runs, a 0.37% throughput
loss. The combined rates overlap across runs. Keep the live service at
two drafts while we investigate the inventory regression.

## Decode speed on the Quadro RTX 8000 48 GB

Both builds ran Sandstone with the same Qwen3.8-27B QUASAR NVFP4 pack.
The [64-token comparison with llama.cpp](turing-nvfp4-code-json.md)
used the same prompts. Here we isolated the [recovery rule](turing-draft-recovery.md)
by reversing its patch in a separate build tree. We ran current, previous,
previous, current in fresh processes. Rates pool timed tokens over native
decode seconds, excluding loading, prefill and the first token.

| Answer | Timed tokens per run | Previous tokens/s | Current tokens/s | Change | Previous → current passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| C# merge | 497 | 73.47 | 73.47 | 0.00% | 138 → 138 |
| PostgreSQL ranking | 263 | 68.20 | 68.88 | +1.00% | 84 → 82 |
| Library JSON | 630 | 56.67 | 57.95 | +2.26% | 252 → 242 |
| Inventory JSON | 702 | 64.89 | 62.54 | −3.62% | 230 → 245 |
| All | 2,092 | 64.26 | 64.02 | −0.37% | 704 → 707 |

Combined rates in run order were 64.21, 64.37, 64.14 and 63.83 tokens/s.
Each process ran a 64-token structured warm-up, then the four prompts in
table order with a 1,536-token limit. Settings were Linux, 250 W, FP16 KV,
4,096 context, one active slot, greedy sampling, seed 42, prompt cache off,
draft logging on and `--spec 4` (up to three drafts). All requests showed
zero reuse. GPU samples peaked at 54.06 °C with no software thermal slowdown.

## Why inventory lost time

After 502 timed inventory tokens both builds reached the same text boundary.
The current build had accepted 327 of 417 drafts (78.4%). The previous
build had accepted 334 of 412 (81.1%). Those rates fall on opposite sides
of the 80% threshold for requesting a third draft.

Over the last 200 tokens, the current build verified three drafts on
23 or 24 of 70 passes. The previous build did so on 48 of 62 passes.
That stretch took about 3.17 s versus 3.00 s in the window logs.
The one-draft variation between current runs left the output unchanged.

Individual retries looked cheaper per token even on inventory. We matched
windows starting at the same output position where recovery allowed a
third draft and the previous build verified two. We excluded suffix
lookups and counted the preceding pass's draft preparation plus the next
pass's setup and verification, divided by tokens emitted in that pass.

| Answer | Matched positions per run | Previous ms/token | Current ms/token |
| --- | ---: | ---: | ---: |
| PostgreSQL | 2 | 14.29 | 12.28 |
| Library | 13 | 17.50 | 15.67 |
| Inventory | 6 | 19.85 | 18.45 |

C# had no recovery overrides. The matched sample is small and excludes
later passes whose starting positions diverged. It cannot predict total
answer time. Window timings exclude up to 7.6 ms per answer of overhead
included in the native decode totals.

## Answer checks

All four runs emitted identical token IDs including the stop token.
Each answer also matched the earlier Sandstone run's first 64 tokens.
Both code answers included Markdown fences despite the code-only prompts.
We removed the fences for execution and left the code bodies unchanged.

- The C# method passed 1,006 checks under .NET 10, including null inputs,
  empty arrays, duplicates, integer extremes and 1,000 seeded random pairs.
  We checked sorted results and that neither input changed.
- PostgreSQL 15 returned the expected six rows across regions and months.
  The query uses `RANK()`, so two products tied for third both appeared.
  A strict three-row limit would require a tie-breaking rule.
- Both JSON answers parsed directly. All ten books and twelve inventory
  items passed field, type and unique identifier checks. These checks
  do not measure writing quality or general model accuracy.

## Testing separate thresholds

On 2026-12-13 we tested keeping the third draft down to 78% acceptance
while still requiring 80% to restore it. The periodic and streak retries
remained available. **Keep the existing 80% rule.** Neither variant
showed a repeatable gain.

We used the same hardware, pack, warm-up and settings as above. Each
fresh process ran library and inventory to completion, then two capped
requests. One switched from prose to a list of even numbers (128 tokens
total). The other switched from a list to prose (160 tokens total).
We selected them because
replaying archived windows showed the thresholds could affect a decision.
All 24 timed responses matched the archived token IDs with zero prompt
reuse. All four CPU header test groups passed on the final candidate.

Applying the gap immediately saved two inventory passes, but the time
after verification, including drafting, rose by 34 ms. Inventory took
30 ms longer. Waiting until 100 drafts had been offered looked better
on the first try, cutting inventory from 244 to 233 passes. The baseline
itself reached 232 passes on the last run.

| Decode tokens/s | Baseline | Delayed gap | Change |
| --- | ---: | ---: | ---: |
| Library | 58.00 | 57.97 | −0.04% |
| Inventory | 63.55 | 63.23 | −0.50% |
| Prose to list | 67.06 | 67.02 | −0.05% |
| List to prose | 66.08 | 65.82 | −0.39% |
| Combined | 61.73 | 61.57 | −0.27% |

Run order was baseline, immediate gap, delayed prototype, final delayed
build twice, baseline. The table pools the two baseline runs and the two
final runs. We excluded both prototypes. The first baseline also served
as the initial screen, so this was an exploratory comparison. Combined
rates ranged from 61.58 to 61.89 tokens/s for the baseline and 61.46 to
61.68 for the candidate. Peak sampled temperature was 53.38 °C with no
software thermal slowdown.

The final build's two inventory runs agreed on window widths and
acceptances through 518 timed tokens. The next pass verified one row
in one run and three in the other. They finished in 242 and 233 passes.
The [window policy](../../src/spec/draft_policy.cpp) learns costs from
round timings, which can vary even when the output stays identical.
The [fixed-cost replay](turing-window-timing.md) confirmed that timing
feedback can change these decisions. The original nine-pass difference
did not recur in the instrumented runs.

## Evidence

The threshold experiment used baseline `725cf21b0`. We kept the
experimental patches, header tests, prompts, output IDs, timings and
GPU samples in a private archive.

- Baseline SHA-256 `a79b6708eabcc287b5a14c1dbf7468fb1b24a358810a99627d57c7fd236c0ec4`
- Final candidate SHA-256 `2d376db110b13e4eabad77c40f5ddeeab4e5387dc531aa11b6bc929a8a2bf7af`
- Threshold archive SHA-256 `7699f33ff8e120af5da84a2a4906831dccfa89c43dc51a6a82851fbd17014923`

The original complete-answer comparison used `746f027af` with and
without `6ab1f3a36`. Its private archive contains the patch, clients, prompts, output IDs,
timings, GPU samples and answer checks.

- Current SHA-256 `638d429103f2f62efbb272de10dc5b33a905f90179841c2756aef2e060fa162c`
- Previous SHA-256 `551efacb4b0058d8f979571861282a5abbd076d3bb62169335261a69e6b84af4`
- Archive SHA-256 `7763a45a8ba42a091feaae2b4f266e1f65de236b844836b5f8c9d4e7ead3a529`

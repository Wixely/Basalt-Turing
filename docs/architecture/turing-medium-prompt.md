# FP16 feed-forward products for medium text prompts

On 2026-12-13, lowering the FP16 cutoff from 1,024 to 512 prompt rows
reduced total prompt time by **17.2–25.5%** on a Linux Quadro RTX 8000
48 GB at 250 W. The two builds disagreed on 2 of 128 next-token choices.
The default remains 1,024 rows pending broader quality checks.

## What changed

Both Release builds used `575b708e1` with identical CUDA event timers.
In B we changed only the default `kPromptHalfRows` in
[`forward.cpp`](../../src/dense/forward.cpp) to 512. The 475-row
vision option and FFN weight cache were off. Both builds read the same
Qwen3.8-27B QUASAR NVFP4 pack with dense matrices on the GPU, embeddings
on the host and no expert tiers. B used the existing FP16 conversion
and FP32 accumulation for gate, up and down products. Other projections
stayed on their original path.

The native client ran one request at a time with these options.

```text
--spec 1 --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0
--ppl-out <per-run file>
```

Each process warmed up on 256 rows, then scored 16 fixed tokens per
length in ascending order with `score=N score_top=0 ppl_t=3`. Every
request reported zero reused tokens. N is the number of rows processed
together. The engine counts one more prompt token, processed separately
to predict the first continuation token. The timings exclude generation.

## Timings

The table gives engine prompt times in run order on non-overlapping
excerpts of the [repeated-document fixture](turing-256k-comparison.md).
The last columns give mean GPU time in the feed-forward stage, including
normalization, quantization, SwiGLU, down projection and residual update.
The percentage compares mean total prompt times.

| Rows | MMQ A1 ms | FP16 B1 ms | FP16 B2 ms | MMQ A2 ms | Prompt time saved | FFN A ms | FFN B ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 797.9 | 658.3 | 659.4 | 793.0 | 17.2% | 503.3 | 366.4 |
| 640 | 983.4 | 796.6 | 794.0 | 983.6 | 19.1% | 627.0 | 437.2 |
| 768 | 1169.8 | 903.4 | 902.7 | 1169.4 | 22.8% | 751.5 | 478.4 |
| 1023 | 1557.1 | 1160.6 | 1160.9 | 1557.1 | 25.5% | 998.7 | 595.0 |

We discarded the first series' stage timings. Its timer grouped 64
calls across request boundaries. With drafting off, the last layer
skips the feed-forward stage. The corrected timer counted 63 calls
per request and synchronized once after the last one. Only the corrected
series appears above. No GPU sample showed thermal throttling.

## Fixed-token quality

The first series used four prefixes from the same starting position.
The second used four disjoint excerpts, starting at offsets 273, 802,
1459 and 2244 in the same fixture. Both series used the actual next
tokens in that fixture. Each build reproduced its full log-probability
files byte for byte on repeat. We counted each position once and
excluded the warm-up.

| Series | Top choices matching A | Mean KL from A to B, nats | Target perplexity B/A |
|---|---:|---:|---:|
| Common start | 63/64 | 0.002736 | 1.0223 |
| Disjoint excerpts | 63/64 | 0.002829 | 0.9902 |
| Combined | 126/128 | 0.002782 | 1.0061 |

Both disagreements occurred at 512 rows. Each build predicted 93 of
128 target tokens correctly. The combined perplexity ratio has a
descriptive 95% bootstrap interval of 0.9765–1.0416, resampling eight
16-token groups with replacement. The groups share one document and
some prefixes overlap. The result cannot establish equivalent quality
on chat or code. We did not run the paired BF16 suite or test MTP here.

## Evidence and next check

The private archive contains both source variants, drivers, fixed input,
build and run logs, GPU samples, per-position comparisons and hashes of
the full distributions. We removed the temporary binaries and raw
distribution files after checking repeatability.

- Timed A executable SHA-256 `888261578e848f763ee1d96273dcaddbbf151ce12c7917328df87582ff09727d`
- Timed B executable SHA-256 `373438fbdb70b97e4090171272e691bdb2df1bddfd0e2ec6943fe91378c9e76e`
- Archive SHA-256 `50f49630726c268f752287b79db02d1b31c333f85bf2e9ebc7181b4d86346e32`

## Two-draft chat and code check

On 2026-12-13 the 512-row cutoff saved **19.0% of prompt time** and
**16.8% of full request time** across the six prompts that switched to
FP16. The two 511-row controls stayed on MMQ and showed less than 0.1%
difference. All 32 timed responses matched their expected answers.

We built A from `8e8b3abd7` and changed only `kPromptHalfRows` from
1,024 to 512 in B. Neither build included the earlier event timers.
The same Linux RTX 8000 at 250 W ran the same dense pack and placement
as above. We kept both optional prompt settings off. Each fresh process
ran one 98-token warm-up followed by eight requests in the same order.
The native client used greedy sampling, seed 42, a 16-token limit and
the model's chat template with thinking disabled. No prompt tokens were
reused. The engine options were

```text
--spec 3 --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0
```

Each cell below averages one chat request and one code request. The
prompt times come from the engine's first-token completion record.
Full request time covers the native client command through the final
response, including decoding. It excludes tokenization and model loading.

| Rows | Prompt A1 ms | B1 ms | B2 ms | A2 ms | Prompt time saved | Full A ms | Full B ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 511 | 805.35 | 806.65 | 807.05 | 807.30 | −0.07% | 923.7 | 923.8 |
| 512 | 806.40 | 660.25 | 662.15 | 807.70 | 18.07% | 923.0 | 776.2 |
| 513 | 870.05 | 749.75 | 749.50 | 871.25 | 13.90% | 987.5 | 867.1 |
| 768 | 1195.80 | 917.15 | 918.65 | 1196.90 | 23.28% | 1335.6 | 1057.6 |

Both builds took longer at 513 rows than at 512. The step appeared in
both repeats. Kernel tiling is one possible explanation. These timings
do not isolate the cause.

Each pair used a different lookup task and a different programming
example. We adjusted run identifiers to hit the target lengths after
templating. Expected answers were fixed before generation.

| Rows | Chat task | Answer | Code task | Answer |
|---:|---|---|---|---|
| 511 | Workshop room | Alder | JavaScript stock sum | 46 |
| 512 | Parcel depot | Lime | C# price lookup | 80 |
| 513 | Reservation size | 44 | SQL cost sum | 30 |
| 768 | Departure time | 11:15 | TypeScript difference | 30 |

The original timing client expected every response to reach its token
limit. We discarded an incomplete run, allowed natural stops and restarted
the full ABBA sequence. Every timed response stopped naturally. All
27 generated token IDs per leg matched across builds and repeats,
including stop tokens. Only 8 of 56 offered drafts were accepted across
the four legs. These brief answers give little evidence about sustained
decode speed or open-ended writing quality.

The private archive contains both forward sources, build commands,
prompts, expected answers, token IDs, protocol transcripts and GPU samples.

- A executable SHA-256 `afb177535a4a8bb5ce0ba0c689be3b3870cf8d7865e23c3d9245ad2f35fac19b`
- B executable SHA-256 `33095f86c37ed193512359ab12565546b8c9bf2548a8cc0f72e190d3541b354b`
- Archive SHA-256 `97049cc92ff3205075f8275d9c1898883c5ebda2edb6959f4d6a61382dbb9603`

## Reference coverage and next check

The available BF16 file has 512-token chunks. The
[quality gate](../../include/basalt/program/ppl_gate.hpp) prefills half
of each chunk, so all 510 scored positions in the two available chunks
follow a 256-row prefill. Both builds use MMQ there. Repeating that
check would miss the arithmetic change.

The [opt-in build check](../precision/qwen38-27b.md#turing-512-row-prompt-option)
repeats these prompts and adds longer assistant continuations.

Owner is the agent. Review on 2026-12-20. Keep the 1,024-row default.
Run the paired quality suite when a matching BF16 chat reference with
512–1,023 prefill rows is available.

# Turing prompt FP16 arithmetic

Measured 2026-12-10. Review 2026-12-17. Owner: agent.

The prompt-only FFN candidate narrows dequantized Q8 activations to FP16
and changes product accumulation. It is not bitwise-neutral. The
[backend and ABBA measurements](../architecture/turing-prompt-half.md)
describe placement, executable hashes and dispatch. Quality qualification
finds no statistically resolved change in the available BF16 diagnostic.
Component tests and one full-context functional run pass, with output
divergence and tail discrepancies described below.

## Reference and scope

Qwen3.8-27B native NVFP4 pack SHA-256:
`5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba`.
BF16 wikitext reference SHA-256:
`9ffb3bd9ca44bd10b7fbf1f52b6691aad929778704299f084e65fdd19e482f30`.
The reference has 100 chunks of 512 token IDs, each with a 256-token
prefix and 255 scored rows, for 25,500 rows. All checks use FP16 KV,
one slot, GPU dense weights and host embeddings on one RTX 8000 at
250 W. There are no expert tiers.

The normal full 100-chunk baseline and candidate runs produce
byte-identical row files, SHA-256
`42f168042ed698779c7fffa2c2bd23fdcfcee8678f972e51b1b743b6c3993553`.
Mean KLD against BF16 is 0.0227748435963, top-1 agreement 93.3411764706%
and PPL 6.82757685443, versus BF16 PPL 6.74111. The paired differences
and confidence intervals are zero, with PPL ratio one. The candidate's
1024-row cutoff means this run checks the unchanged decode and short
prompt path only.

## Wide-arithmetic BF16 diagnostic

A private diagnostic executable enables the new product for the
reference's 256-row prefix. It zero-pads only the GEMM activation matrix
to 1024 rows and computes unused outputs in the existing 4096-row arena.
Token IDs, sequence positions, recurrent state, attention and scored rows
stay unchanged. The production cutoff remains 1024; this diagnostic
executable must not be deployed or used for performance claims.

The component check compares padded widths with the same fixed-wide
product arithmetic. This permits a BF16-reference assessment of changed
prompt arithmetic without constructing a new model or reference pack.
It does not replace a matching reference at actual long-context positions.
The ordinary full-run baseline supplies the paired rows. Whole-chunk
bootstrap uses 2000 resamples, seed 42, and percentile 95% intervals.

```sh
basalt-bench --model PACK --engine WIDE_DIAGNOSTIC --fixtures data/bench \
  --kld 100 --kld-t 3 --kld-base BF16_REFERENCE --spec 3 \
  --logs LOGDIR --power-label 250W -o json -- \
  --kv fp16 --max-context 4096 --max-running 1 --prompt-cache 0
```

| Metric | Baseline | Wide diagnostic | Paired change, 95% interval |
|---|---:|---:|---|
| Mean KLD to BF16 | 0.022774844 | 0.022886790 | +0.000111947 [-0.0000627545, +0.000298137] |
| Top-1 agreement, % | 93.341176 | 93.333333 | -0.007843 pp [-0.117647, +0.101961] |
| PPL | 6.827577 | 6.826935 | Ratio 0.999906 [0.999291, 1.000529] |

Both KLD and top-1 changes fall within their paired error bars, meeting
the repository's default-path bar on this dataset. This result is not
proof of numerical identity or absence of loss on other tasks.
The 99th-percentile KLD falls from 0.227960 to 0.223931, but maximum KLD
rises from 6.030184 to 6.998574. That worst row is chunk 80, position
380: both builds choose token 14674 while BF16 chooses 31. Aggregate
confidence intervals do not clear this larger tail discrepancy.

## Distributions after complete prompts

Four fixed prompts preserve the complete question, end-of-user marker,
assistant header and empty thinking closure. They contain 1025, 4097,
8193 and 16385 input tokens. The baseline generates the teacher-forced
continuation; both engines score its first 32 tokens at each length,
retaining full-vocabulary rows. All 128 baseline top choices match the
generated target, and all candidate top choices match the baseline.

| Prefix rows | Mean KLD, baseline to candidate | Target PPL ratio |
|---:|---:|---:|
| 1024 | 0.000196829 | 0.998335 |
| 4096 | 0.000219867 | 1.002382 |
| 8192 | 0.000373094 | 1.000830 |
| 16384 | 0.000354037 | 0.997038 |

Pooled mean KLD is 0.000285956832183, maximum 0.00289252625027;
target PPL ratio is 0.999644163991. Maximum log-probability discrepancy
is 0.7967453 across the full vocabulary. This small, related prompt set
is a numerical diagnostic, not independent task accuracy or a BF16 chat
quality result. Greedy agreement for these forced rows does not establish
free-generation identity for arbitrary prompts.

## Document-continuation outliers

An earlier diagnostic truncates the user document at the same four
prefix lengths and forces 32 continuation rows. Across 128 rows, mean
KLD is 0.0937176323968, maximum 6.95586571299, and top choices match
125 times. Target PPL ratio is 0.625540429803, with maximum
log-probability discrepancy 21.755. The largest discrepancy occurs at
position 4123, where both engines prefer EOS; another large discrepancy
at 4119 changes the top choice from EOS to token 12366.

These are large distribution changes. Forcing continuation inside a
truncated user message may contribute to the sensitivity, but that cause
has not been established. The better complete-prompt result does not
clear these outliers or justify calling the candidate lossless.

## Operation errors and full-context output

Across the selected widths and both output strides, nine CPU-double
samples per case compare with the actual FP16 operands. Maximum absolute
error is 0.000130742788 and relative error 0.0000883429802, using a 0.01
denominator floor. Against the original dequantized Q8 codes and FP32
scales, sampled maxima are 0.00191760226 absolute and 0.00438068822
floor-relative. The latter includes activation narrowing error.

Complete output comparisons with MMQ reach 0.00454902649 absolute and
0.426677894 floor-relative error. Values near zero are sensitive to
relative-error reporting. Selected widths, moved rows and captured graph
replay preserve bits within the new path. Extreme rows cover zero and
power-of-two activation scale exponents of -100 and +100; all scale bytes
and FP4 codes pass with zero error for those constructed cases.

The 256K run generates 256 tokens and terminates at the length limit.
Its first 103 output IDs match the frozen baseline, with the first
difference at zero-based index 103; 151 aligned IDs differ overall.
The resulting excerpts are coherent on a manual spot check, which does
not replace a semantic evaluation. Arithmetic changes can alter a near-tie
and subsequent continuation; the cause at that first branch has not
been isolated by a full-vocabulary 256K comparison.

## Remaining checks

The candidate is deployed after API validation; the prior runtime remains
available for rollback. Owner agent: run the paired 256K comparison.
The current single run provides functionality and stage timing, not a
paired long-context speed claim. Raw rows, scorer sources and checksums
are described in the [evidence record](../architecture/turing-prompt-half.md#evidence-and-storage).

Owner TBD: obtain a matching chat-reference suite and assess semantic
long-context tasks. Other packs, concurrency and Windows runtime remain
unqualified. Arbitrary within-row activation dynamic range can lose
small values when narrowed to FP16 even after row normalization.

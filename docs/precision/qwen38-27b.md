# Qwen3.8-27B precision

What the dense stack computes in, where it rounds, and what that costs against the BF16 model.
Method: the [quality suite](quality-suite.md) (preferred). The KLD, PPL and top-1 figures on this page were measured with [wikitext KLD](quality.md#wikitext-kld).

## Weights

The published pack, from QUASAR's quantization-aware checkpoint ([model file](../model-file/qwen38-27b.md)):

| Tensors | Stored as | From QUASAR's checkpoint |
| --- | --- | --- |
| MLP gate, up, down; GDN qkv, z, out; attention q, k, v, o | NVFP4_PLANES (E2M1, UE4M3 per 16, FP32 per matrix) | bit for bit (the FP32 scale is 1 / weight_global_scale, rounded once) |
| Output head | F8_E4M3 rows (E4M3 codes, FP32 per row: amax / 448) | its BF16 values rounded once to nearest |
| GDN a, b | BF16 | its NVFP4 values rounded once to nearest (within 2^-9 relative) |
| GDN conv; norms | BF16, F32 | as stored (norms with the offset folded in, exact) |
| Token embedding | BF16, in page-locked RAM | as stored |
| MTP layer, block drafter | Q8_0 from BF16; the block drafter's projections rounded to NVFP4 at load (its conv stays Q8_0) | drafting only: cannot change output |

A pack converted from NVIDIA's checkpoint holds its MLP and output head as NVFP4_PLANES and its GDN and attention projections
as F8_E4M3 (E4M3 codes, FP32 per matrix), both bit for bit; the rest as above.

## Where each stage rounds

- **Products:** NVFP4 matrices: in decode windows each E2M1 code times its UE4M3 group scale is converted to bf16 exactly and
  multiplied by the window's bf16 rows on the bf16 tensor cores with fp32 accumulation; prompt chunks run them W4A4 on every
  chunk: each row rounded to FP4 (E2M1 with a UE4M3 scale per 16 values against a per-row FP32 scale, amax / (6 x 448)) and
  multiplied on the FP4 tensor cores, fp32 accumulation, the GDN and attention products writing BF16 rows for the next step.
  An NVFP4 matrix's FP32 scale is applied to its fp32 output. The FP8-row head runs in decode windows only (a prompt chunk
  gives no logits; its last token runs as a decode window): codes converted to bf16 exactly, multiplied by the window's bf16
  rows with fp32 accumulation, each output row times its row's FP32 scale. F8_E4M3 projections (NVIDIA's pack): in prompt
  chunks the activations are rounded to E4M3 once per row (scale amax / 448) and multiplied on FP8 tensor cores (W8A8, as
  NVIDIA's checkpoint specifies; its static input_scale is not used); in decode windows as the head, with the matrix's FP32
  scale at the end.
- **Linear decode windows:** a row's products are summed in K slices fixed by the matrix's shape and added in order, and the
  attention splits a row's cells by position alone, so a token's arithmetic is the same in a drafted window and in plain
  decoding: greedy output with drafting is bitwise plain greedy, alone or beside other slots. Tokens read through the
  prompt path round differently from decoded ones, so this holds where every request reads the same prompt the same way. A
  thinking budget stops the engine on its last token and the answer continues the engine's own state, so it holds there too.
  When the server cuts off a thinking loop, the tokens the engine wrote past the cut are read again through the prompt path,
  and that reply can differ in the last bits between runs.
- **GDN:** fp32 state and conv history. Decode windows replay accepted rows into the state; prompt chunks run the chunked delta
  rule with q/k in BF16 and the state in fp32 (shared with Flash-Next). The prompt's a/b projections (BF16 weights) take the
  normed rows as two bf16 terms on tensor cores (about fp32's precision), the gates applied in the same kernel.
- **Attention:** K and V stored fp16, or with `--kv int8` as int8 codes and an fp16 scale per 64 values (amax / 127, codes rounded
  to nearest against the stored scale); with `--kv-resident` the positions in RAM are read where they live, the same bytes in
  the same order (bitwise the output with every position on the card). With `--kv nvfp4` each 16 values take an E4M3 scale
  (amax / 6) and E2M1 codes rounded to nearest against it; K, and every query read against it, is first turned by the
  normalized 256-point Hadamard transform (orthonormal, so the dot products are unchanged before rounding), V is stored as it
  is. Decode reads them with fp32 dot products and softmax (int8: code x scale in fp32; nvfp4: code x scale exact in fp32,
  then fp16), in chunks of 64 cells folded in a fixed order. A prompt chunk on an nvfp4 cache first rounds the layer's
  positions to int8 by the int8 cache's rule into one model-wide copy, and reads that as below.
  Prompt chunks, fp16 cache: QK^T with fp16 q and k on tensor cores, fp32 accumulation; P V with fp16 p and v, each tile of
  32 cells summed in fp16 and added to the fp32 output. int8 cache: q rounded to int8 per 64 values (amax / 127), each
  64-value group's integer sum times both scales in fp32; P V in 8 bits (Infernix's prompt-pv8): per 64-value V group
  each probability times its cell's fp16 scale, rounded to u8 against the row's largest product in the 64-cell tile
  (255 = that maximum), times the stored V codes on the int8 tensor cores with exact int32 sums, scaled back into the
  fp32 output; long prompts split the cells and merge the splits in fp32. Softmax in fp32. Measured against serial
  decode (the prompt path vs the same prompt one token at a time, int8 KV, natural text, NVIDIA's pack): KL 0.059 at 16,023 tokens and
  0.016 at 64,023, the same next token (one row each, BF16 activations in both paths). The gate's int8-KV rows below read
  this path.
  With the experimental `--kv k8v5` both sides are turned by the normalized Hadamard transform and stored as Q8_0 K blocks
  (fp16 scale per 32 values) and Q5_1 V blocks (fp16 scale and minimum per 32); every query is turned the same way and the
  attention output is turned back once after the softmax, before the gate. Decode reads the blocks directly (fp32 dot
  products and softmax), prompt chunks stage the decoded blocks as fp16 tiles for the tensor cores. Not with `--kv-resident`
  and one card only.
- **Residual and norms:** prompt chunks keep the residual stream in BF16 (each add in fp32, rounded once) and pass BF16
  activations between kernels (qkv, z, the conv output, q/k/v, the normed rows for GDN's a/b); norms and softmax in fp32.
  Decode windows keep the residual in BF16 by the same rule (every add in fp32, rounded once, in the window gemm's epilogue),
  and the products read BF16 rows that the producing kernels write.

## Quality against BF16

Reference: [quality](quality.md#the-bf16-reference). 100 chunks, 25,500 rows, one RTX 5090 at 400 W.

| Pack | PPL | KLD mean | KLD median | KLD p99 | Top-1 |
|---|---:|---:|---:|---:|---:|
| QUASAR, every projection NVFP4, the head FP8 rows (the published pack), `--kv fp16` | 6.8388 | 0.0262 | 0.0119 | 0.252 | 92.82% |
| The same, `--kv int8` | 6.8260 | 0.0259 | 0.0118 | 0.252 | 92.89% |
| The same, `--kv nvfp4` | 6.8600 | 0.0283 | 0.0134 | 0.267 | 92.69% |
| The same, `--kv k8v5` | 6.8333 | 0.0259 | 0.0120 | 0.252 | 92.90% |
| QUASAR with the head rounded to NVFP4 (`--head nvfp4`), `--kv fp16` | 6.8622 | 0.0312 | 0.0168 | 0.265 | 91.83% |
| The same, `--kv int8` | 6.8498 | 0.0308 | 0.0168 | 0.267 | 91.87% |
| NVIDIA's checkpoint: NVFP4 MLP and head, F8_E4M3 GDN and attention, `--kv fp16` | 6.7843 | 0.0239 | 0.0128 | 0.209 | 92.52% |
| The same, `--kv int8` | 6.7814 | 0.0240 | 0.0129 | 0.203 | 92.56% |
| Reference (a converter experiment, FP32 prompt rows): QUASAR with the head Q8_0, near its BF16 values, `--kv fp16` | 6.8335 | 0.0256 | 0.0111 | 0.257 | 93.13% |

The head carries most of QUASAR's gap: rounding its BF16 head to NVFP4 costs KLD 0.0058 over a Q8_0 head, and FP8 rows (an
FP32 scale per row) win back most of it at 0.55 GB more on the card. Against NVIDIA's pack, QUASAR's has the higher top-1 and
the lower median, NVIDIA's the lower mean and p99. NVIDIA's GDN and attention projections keep 8 bits where QUASAR's take 4;
QUASAR's weights take 2.4 GiB less on the card and decode faster ([guide](../models/qwen38-27b.md#speed)).

The base scores 6.7411 on the same rows. Each chunk's first half is read as one 257-row prompt and the scored rows are then
decoded against it, so every scored row sees a cache and recurrent state the prompt path wrote, W4A4 on the NVFP4 matrices at
any chunk length (as the checkpoints and Infernix do). Decode never uses it.

`--kv k8v5` is lossless against both the int8 and fp16 caches on these rows: paired over the 100 chunks, dKLD +0.00008
[-0.00041, +0.00058] against int8 and -0.00041 [-0.00102, +0.00016] against fp16, top-1 +0.01 and +0.06 points (intervals
contain 0). Its p99.9 is lower than both (0.67 against 0.69 and 0.74) and one row's maximum is higher (6.08 against 3.96
and 6.67). Two runs of one format, and T 3 windows against T 1 (5,100 of 5,100 rows), are row-for-row identical. At 16,384 tokens prefill is 11,256 tok/s against int8's 14,126
and fp16's 12,246; struct decode is 789 tok/s against 811 and 830.

## Two cards

`gpu-mode peer` and `gpu-mode split` give the tokens of one card, greedy, at 65,536 context on conversation, struct, prose and a
16,672-token prompt (`tools/gpu_identity.py` against `--gpu 0`): the second card runs the main card's kernels on the same rows.

## Context past 262,144

`--rope-scaling yarn --rope-scale F` rotates every query and key by YaRN, as transformers' Qwen3.5 rotary and llama.cpp's
`rope_multi` do for the interleaved M-RoPE: each of the 32 rotated pairs keeps its trained frequency (pairs 0 to 14 at the
defaults, beta 32 and 1 over the trained 262,144), takes 1/F of it (pairs 22 to 31) or a blend between, whichever position
(t, h, w) it rotates by, and cos and sin are scaled by 0.1 ln F + 1. The frequencies are worked out once in double precision;
prompt chunks and decode windows rotate by the same table. Every position turns the scaled way, short ones too, which costs a
little there (the gate on 20 chunks, `--kv int8`; llama.cpp's YaRN on unsloth's Q4_K_M, same text, for scale):

| | PPL | KLD mean | Top-1 | llama.cpp PPL |
| --- | ---: | ---: | ---: | ---: |
| Off | 7.0321 | 0.0257 | 93.14% | 6.9154 |
| `--rope-scaling yarn --rope-scale 2` | 7.0708 | 0.0274 | 92.73% | 6.9339 |

Past the trained length, a passphrase hidden at 10%, 50% and 90% of a 380,541-token prompt (synthetic filler, `--max-context
400000 --kv int8`, YaRN x2) was found at every depth, and at 25% and 75% of 500,573 tokens (`--max-context 524288
--kv-resident 200000`).

## Sampling with drafts

A sampled request (temperature above 0, `top_k` 1 to 64) that gives no `seed` drafts by speculative sampling. The block
drafter draws each draft from its own distribution q, the softmax of its selector's scores over its 16 candidates at the
request's temperature, on a Philox stream of its own. The window keeps draft d with probability min(1, p(d) / q(d)), p the
target row's distribution after the sampler chain, and at the first draft it does not keep it draws the token from
max(p - q, 0), renormalized; a window whose drafts are all kept draws its last token from p. Every token then has p's
distribution exactly. `sampler_drawn_parity` checks it on each sampler implementation the engine runs: 180,000 draws a case
give a total-variation distance of 0.001 to 0.003 from p (the sampling noise) and keep the draft as often as the sum of
min(p, q).

Which tokens come out depends on the drafts, and so on the windows the draft policy picks from measured round times. With DFlash 2, a request
with a `seed` keeps the plain rule instead (the drafter's best candidates, kept where the row's own draw is the draft), so its
reply is the same at any window. Greedy requests, `top_k` 0 or above 64, lookup drafts and the MTP drafter also keep the
plain rule, which is exact too.

## UBTree verification

UBTree uses the same target weights. Its branching verifier computes the recurrent state through ancestor contributions,
which reorders floating-point operations relative to a linear window. Greedy output can consequently differ from plain
decoding. A proposal with at least seven eighths of its nodes on one path keeps that path and uses ordinary causal
verification. Sampled requests use causal chains, keeping random draws indexed by token position. Narrow lists without a
seed use the rejection sampler described above, with 64 selector candidates.

On 100 fixed wikitext chunks (25,500 scored rows, int8 KV), T=3 teacher-forced windows routed through the ancestry kernels
against the same rows with linear verification:

| Verifier | Mean KLD | Top-1 | PPL / BF16 PPL |
| --- | ---: | ---: | ---: |
| Linear | 0.025851 | 92.890% | 1.012593 |
| Ancestry | 0.025724 | 92.863% | 1.012512 |

Paired differences, with 95% intervals from 10,000 whole-chunk bootstrap samples: KLD -0.000126
[-0.000336, +0.000013], top-1 -0.027 percentage points [-0.102, +0.047], PPL ratio 0.999919
[0.999686, 1.000151]. No significant quality change was detected on these rows. The reference is
`qwen38-27b-bf16-base.kld`, SHA-256 `9ffb3bd9ca44bd10b7fbf1f52b6691aad929778704299f084e65fdd19e482f30`.
The diagnostic run adds `--diag-tree-verify` to `basalt-bench --kld 100 --kld-t 3 --kld-base BASE -- --kv int8 --spec 5`.

These teacher-forced windows are chains; branching recurrence is also checked against a double-precision CPU reference
at 16 and 32 nodes, with maximum relative error 2.52e-6 at the 27B geometry. This is a wikitext check, not the full chat
quality suite.

## Agreement with Hugging Face

Four short prompts (5, 15, 21 and 60 tokens; the last a chat-templated question), every position's logits through the decode
path against Hugging Face transformers' own Qwen3.5 modules run in fp32 on the CPU, with NVIDIA's pack's NVFP4 and FP8 weights
dequantized (`basalt --diag-serial-prompt --diag-logits`):

| Prompt | Positions | Top-1 agreement | Mean KL | Max KL |
| --- | --- | --- | --- | --- |
| 0 | 5 | 5 of 5 | 0.0001 | 0.0001 |
| 1 | 15 | 15 of 15 | < 0.0001 | 0.0001 |
| 2 | 21 | 21 of 21 | < 0.0001 | 0.0002 |
| 3 (chat) | 60 | 59 of 60 | 0.0010 | 0.013 |

The prompt path's last position has the same top-1 on all four, KL at most 0.001 on the plain text and 0.11 on the chat
prompt, where the prompt MLP reads its rows in FP4. For scale, the same reference run on the BF16
model against the NVFP4 weights: 91 of 101 top-1, mean KL 0.01 on plain text and 0.18 on the chat prompt: the checkpoint's
quantization, not the engine.

## Turing NVFP4 block products

Measured 2026-12-07; review 2026-12-14. The sm_75 integration converts
NVFP4 weight planes to blocks in place. Prompt products use MMQ with Q8
activations; decode uses Q8_1 rows with FP16 scales. Tensor scales,
BF16 residual adds and the FFN gate/up/SwiGLU products have fused
epilogues. The Blackwell reference path retains its existing arithmetic.

The paired wikitext gate covers all 100 chunks and 25,500 scored rows
with FP16 KV, context 4096, one running request and no drafting, on one
RTX 8000 at 250 W. All dense weights stay on the GPU, with no expert
tiers and the same idle API residency in both runs. BF16 reference PPL
is 6.74111.

| Backend | Mean KLD | Top-1 | PPL | KLD p99 | Maximum KLD |
|---|---:|---:|---:|---:|---:|
| Previous planes path | 0.0262384 | 92.8431% | 6.82859 | 0.264788 | 4.12963 |
| Block products with Q8 activations | 0.0228112 | 93.2706% | 6.82810 | 0.226854 | 5.70311 |

Paired percentile 95% intervals from 2,000 whole-chunk bootstrap draws,
seed 42: KLD difference -0.00342727 [-0.00419380, -0.00264577],
top-1 difference +0.427451 percentage points [0.223529, 0.639216],
and candidate/baseline PPL ratio 0.999929 [0.997946, 1.002130].
The mean KLD and top-1 improve; PPL remains within the paired error bar.
Maximum KLD rises on the same existing outlier, chunk 80, position 380.
Both backends have 13 rows with KLD above one.

The command, run once per engine, is:

```sh
basalt-bench --model PACK --engine ENGINE --kld 100 --kld-t 1 \
  --kld-base BASE --spec 1 --logs ROWS --power-label 250W -o json -- \
  --kv fp16 --max-context 4096 --max-running 1
```

The reference SHA-256 is
`9ffb3bd9ca44bd10b7fbf1f52b6691aad929778704299f084e65fdd19e482f30`.
Baseline engine SHA-256:
`5bc6de498a8b485007010353c74be557e6316e2997243c735aab627f42872f2b`.
Candidate engine SHA-256:
`d644eb435cf1d5369b045c0b44e003abeb5cc128955d35d65686a340161be454`.
Source baseline: `4cb8b7550e0610259771ee8a65568c4bf172486f`, plus
the retained `vector-qualified.patch`, SHA-256
`08f5dec213658630d55ed81449b6224e1169f25c71d1c7d139451dc4c4c688d9`.

The retained `vector-qualified-evidence.tar.xz` has SHA-256
`b1ecb4b907f65519eee9f6a9077a7e2926b3ec7e33ebf76f66983948a9ec2772`.
It contains the source patch, build commands, kernel parity, both complete
row files, paired scorer source and output, reference checksums and
telemetry. Peak sampled temperature is 60.56 C, with no sampled thermal
slowdown. Blackwell forward instructions and relocation records match
the previous build in the C++ compile check.

Coverage is the full wikitext reference. The normal build reproduces all
510 prefix-check rows, and its API checks pass. The
[packing integration](../architecture/turing-packing.md) also reproduces
all 510 rows and the checked greedy output, with a small measured lead
over llama.cpp on all three performance fixtures. This is an integration
identity check against the qualified build. Matching chat-suite reference coverage and Windows
execution remain pending, owner TBD.

## Turing multi-warp products

Measured 2026-12-08; review 2026-12-15. Four warps per NVFP4 output row
change the FP32 summation order while retaining the packed weights and
activation bytes. The paired gate scores all 100 chunks and 25,500 rows
at T=1, FP16 KV, context 4096 and one running request on one RTX 8000
at 250 W. All dense weights remain on the GPU with no expert tiers.

Mean KLD changes from 0.0228111742 to 0.02277483645 and top-1 agreement
from 93.27058824% to 93.34117647%. Paired 95% intervals from 2,000
whole-chunk bootstrap draws, seed 42, are [-0.00016220, 0.00008382] for
the KLD difference, [-0.03137, 0.17647] percentage points for top-1, and
[0.99947125, 1.00036023] for the candidate/baseline PPL ratio, whose
estimate is 0.99992295. Aggregate quality meets the bar within the paired
error bars. The worst KLD increases from 5.703110 to 6.030184 at chunk 80,
position 380; rows above one increase from 13 to 14.

The [matrix layout report](../architecture/turing-matrix-layouts.md) records
the exact baseline and candidate hashes, configuration, commands and
performance evidence. The normal integration reproduces the candidate's
checked greedy output and 510 prefix quality rows. Matching chat-reference
coverage and Windows execution remain pending, owner TBD.

## Turing FP8 head

Measured 2026-12-08; review 2026-12-15. Eight independent FP32 partial sums
and wide FP8/BF16 loads change head rounding. The full paired wikitext
gate against the same starting packing build covers 100 chunks and 25,500
rows, with the four-warp products enabled. Mean KLD is 0.0227748436 versus
0.0228111742; top-1 is 93.34117647% versus 93.27058824%.

Whole-chunk bootstrap with 2,000 draws and seed 42 gives paired 95%
intervals [-0.0001621976931, 0.00008383333962] for KLD difference,
[-0.03137254902, 0.1764705882] percentage points for top-1, and
[0.9994712576, 1.000360236] for the candidate/baseline PPL ratio,
estimated at 0.9999229475. The aggregate bar passes within its error bars.
The increased worst-row KLD and 14 rows above one remain as reported for
the four-warp products. Chat-reference coverage remains pending.

The command is the block-product gate above with `--kld 100 --kld-t 1`,
the same BF16 reference checksum and pinned GPU placement at 250 W.
The [head report](../architecture/turing-head.md) pins candidate and baseline
hashes, full-gate evidence names, kernel parity, engine ABBA and integration
identity. The normal combined binary matches all 510 prefix quality rows
and the checked greedy output of the full-gate candidate.

Turing [INT8 KV cache](turing-int8-cache.md) and
[two-token MTP](turing-mtp.md) have separate parity, quality and timing reports.

## Turing 512-row prompt option

Checked 2026-12-13 on a Linux Quadro RTX 8000 48 GB at 250 W.
`SANDSTONE_TURING_FFN_512=ON` selects the existing FP16 prompt path
for NVFP4 gate, up and down products from 512 rows. The default is
1,024. The choice applies to prompt chunks, so a 513-token text request
can qualify when the last token runs separately. The 475-row vision
configuration also changes other projections and is mutually exclusive
with this option. Its FFN cache still requires that configuration.

FP16 activation conversion and matrix accumulation can change the next
token. In the [fixed-token comparison](../architecture/turing-medium-prompt.md#fixed-token-quality),
the two cutoffs agreed on 126 of 128 top choices. Both predicted 93
targets correctly. Mean KL from the default to the candidate was
0.002782 nats. The candidate/default perplexity ratio was 1.0061
(descriptive 95% interval 0.9765–1.0416). These are comparisons between
two NVFP4 builds on excerpts from one document.

We rebuilt both configurations from `a910662ae` plus the option patch
and ran the [two-draft check](../architecture/turing-medium-prompt.md#two-draft-chat-and-code-check)
with the same model, flags and eight prompts. Both reproduced the saved
answers. We also compared a dispatcher briefing and a TypeScript response
capped at 96 tokens each. The latter mostly repeated the input, so we
asked for the function without the input table in a third request.
Both builds produced the same 144-token answer including the stop token,
with the expected three region names. All 363 generated IDs across
the eleven requests matched. We did not execute the generated code.

The [published chat reference set](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/main)
had no Qwen3.8-27B entry at review. The [WikiText reference](https://huggingface.co/datasets/jesdga/basalt-kld-bases/blob/main/qwen38-27b-bf16-base.kld)
uses 512-token chunks and prefills only 256 rows. It cannot exercise
this change. Paired BF16 qualification remains open. Review on 2026-12-20.

The private archive contains the patch, commands, configuration checks,
prompts, responses and GPU samples.

- Default executable SHA-256 `395b143a3203371bb39e9b9b24826f486f48d4da14c1e7a692abf5ad28187300`
- Opt-in executable SHA-256 `0a86582e454ffd61e4077540b478db0d16e8f73e49f0f23b64bd4d7c2ed5e794`
- Archive SHA-256 `3de2ac857cc941a533367446f82c661adcb09c09b664ecf25e1f298418038f18`

## Turing verification windows

On 2026-12-22 and 2026-12-23 we compared the packed NVFP4 reader at
`74ad2d62b` with [direct Q8 packing and fused Gated DeltaNet](../architecture/turing-format-trials/verification.md)
(build tree `2d330496c1c25fe40a9df554513dc24d2804a82f`). We ran both
builds at each window size on one Linux Quadro RTX 8000 at 250 W.
Each run scored the same 25,500 positions across all 100 WikiText chunks.

All four rows.tsv files matched byte for byte. The intervals below
use 2,000 whole-chunk bootstrap samples with seed 42.

| Metric against BF16 | Both builds, both widths | 95% interval |
| --- | ---: | ---: |
| Mean KLD | 0.02277484 | 0.02111378 to 0.02461341 |
| Top-1 agreement | 93.3412% | 92.9765% to 93.6785% |
| Perplexity ratio | 1.012828 | 1.008930 to 1.016864 |

At each width the paired differences in mean KLD and top-1 agreement
were zero with 95% intervals [0, 0]. Candidate/baseline perplexity was
1 with interval [1, 1]. The published chat suite had no matching
Qwen3.8 27B reference at review on 2026-12-23.

Run each engine with `T=4` and `T=3`, using a separate log directory
for each run and the Qwen3.8-27B-QUASAR-NVFP4 pack.

```sh
basalt-bench --engine "$ENGINE" --model "$PACK" --fixtures data/bench \
  --kld 100 --kld-t "$T" --kld-base "$REFERENCE" --spec "$T" \
  --seed 42 -o json --logs "$LOGS" -- --max-context 4096 --kv fp16 \
  --max-running 1 --prompt-cache 0
```

SHA-256 checksums

- [BF16 reference](https://huggingface.co/datasets/jesdga/basalt-kld-bases/blob/main/qwen38-27b-bf16-base.kld) `9ffb3bd9ca44bd10b7fbf1f52b6691aad929778704299f084e65fdd19e482f30`
- Baseline engine `c76fffff4502877f991ee31060e0259213c1052f31f044097ec12e7358df06a4`
- Candidate engine `52af7219defb25c87a69616fb0485f01a8c14a9b080a7ee7e6161855ef3207e5`
- Each score file `42f168042ed698779c7fffa2c2bd23fdcfcee8678f972e51b1b743b6c3993553`

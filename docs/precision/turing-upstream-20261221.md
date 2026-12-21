# Turing upstream comparison, 2026-12-21

We compared the clean fork at `9ff408847` (A) with Basalt `3573dd88f` plus the Turing changes (B).
The Qwen3.8 build used source tree `84d367013`. The Qwen4 build used `0b64e9772`,
which adds an INT8 dispatch fix in a translation unit excluded from Qwen3.8.
Upstream `c999beb79` changes one community result. It leaves the engine unchanged.

## Setup

One Quadro RTX 8000, 250 W, Linux x86-64, driver 620.70.10, CUDA 13.0.88,
Release, SM75. We built each model separately with
`BUILD_TESTING=OFF`, `BASALT_PYTHON_ENV=OFF` and `SANDSTONE_TURING_VISION_FP16=ON`.
For `qwen35` we also enabled `SANDSTONE_TURING_PROMPT_480` and `SANDSTONE_TURING_FFN_CACHE`.
Both revisions used the same packs, fixtures and expert profile.

Each column starts a fresh process. The conversation fixture runs before prefill.
The 2,048-token depth gives a 2,110-token prompt. All eight generations reached the stop token.

```sh
basalt-bench --engine ENGINE --model PACK --fixtures data/bench -t conv -p 2048 \
  --spec 4 --seed 42 -o json --logs RUN -- \
  --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0
```

For Qwen4 we appended these engine arguments to keep all 10,240 experts on the GPU.

```sh
--ple-io direct --short-read 0 --prefill 256 --drafter dflash2 \
  --expert-cache 10240 --expert-profile data/profiles/qwen4exp-40x256.prof
```

## Qwen3.8-27B-QUASAR-NVFP4

| Metric | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| Tokens/s | 57.3894 | 57.4546 | 57.3910 | 57.2371 |
| Decode ms | 18679.4 | 18658.2 | 18678.9 | 18729.1 |
| Passes/s | 21.6281 | 21.6527 | 21.6287 | 21.5707 |
| Tokens / passes | 1072 / 404 | 1072 / 404 | 1072 / 404 | 1072 / 404 |
| Prefill ms | 1996 | 2003 | 2005 | 2008 |

Mean decode rose 0.19%. Mean prefill took 2 ms longer. Both changes fit within
the baseline spread. Ten separate temperature-zero prompts produced the same 576 tokens.

The published chat suite had no reference for this model. We used the complete
WikiText reference `qwen38-27b-bf16-base.kld` from
[basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases).
Its SHA-256 is `9ffb3bd9ca44bd10b7fbf1f52b6691aad929778704299f084e65fdd19e482f30`.

```sh
basalt-bench --engine ENGINE --model PACK --fixtures data/bench --kld 100 --kld-t 3 \
  --kld-base qwen38-27b-bf16-base.kld --spec 3 --seed 42 -o json --logs RUN -- \
  --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0
```

The two 25,500-row TSV files match byte for byte. Both have SHA-256
`42f168042ed698779c7fffa2c2bd23fdcfcee8678f972e51b1b743b6c3993553`.
We resampled whole chunks in pairs 2,000 times with seed 42.

| Metric | Both builds | 95% percentile interval | Paired change (95%) |
| --- | ---: | ---: | ---: |
| Mean KLD | 0.02277484 | 0.02111378 to 0.02461341 | 0 [0, 0] |
| Top-1 agreement | 93.3412% | 92.9765% to 93.6785% | 0 [0, 0] |
| PPL / BF16 PPL | 1.012828 | 1.008930 to 1.016864 | 0 [0, 0] |

## Qwen4-35B-A3B-NVFP4

| Metric | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| Tokens/s | 102.110 | 104.966 | 105.097 | 102.270 |
| Decode ms | 10606.2 | 10317.6 | 10304.8 | 10589.6 |
| Passes/s | 38.8452 | 39.9318 | 39.9814 | 38.9061 |
| Tokens / passes | 1083 / 412 | 1083 / 412 | 1083 / 412 | 1083 / 412 |
| Prefill ms | 2350 | 2343 | 2342 | 2351 |

Mean decode rose 2.78% from 102.19 to 105.03 tokens/s. Prefill took 8 ms less.
Each run accepted 671 of 1,079 draft tokens. Ten separate temperature-zero prompts
produced the same 573 tokens. This comparison includes the [earlier PLE change](../sandstone-qwen4.md).

The original candidate trapped in verification because a shared expert asked for an
INT8 tile kernel that needs SM80. On SM75 we now issue one GEMV per matrix.
The `turing_i8row_parity` target checks both shared projections and a partial tile.
For windows 1 through 8, max absolute and relative errors against a double-precision
CPU reference were zero on the exactly representable inputs. The upstream INT8 window
test also matched single-column launches bit for bit through 320 columns.

We used [basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2)
file `qwen4-35b-a3b/ref_qwen4_35b.safetensors`, SHA-256
`d8626219fa1193f6de877f7fbb9091de9bd6158116667f8b05247bd5b0ecb626`.
We kept all 417 conversations, including seven over 5,120 tokens.
The longest had 32,128 tokens. As in the native assistant gate, we kept the full token
stream and started scoring at the first prediction whose target has role 1.
For the Python scorer we retained the reference distributions at those assistant
positions only. Each run used a 32,768-token context, the Qwen4 arguments above,
`--spec 4`, FP16 KV, one slot and no prompt cache.

We ran the project's `basalt_score.py` in batches with a time limit and resumed
between conversations. Each request used `score_top=256 ppl_t=16`. The two sets
of 417 output files match byte for byte, including the rows after the first
assistant turn. The paired scorer checked all 205,459 assistant positions.

```sh
python tools/quality_suite/score.py assistant.safetensors \
  --basalt rows-integration/conv_*.txt --basalt2 rows-base/conv_*.txt \
  --basalt-position source --boot 2000 --json measures4.json
```

The table gives one standard error from resampling conversations. The scorer
bounded 3,748,776 reference token entries absent from each build's top 256
by that row's smallest reported log probability. This limits the absolute
KLD estimate equally for both builds. One target was outside the reference top K, leaving
205,458 positions for perplexity.

| Metric | Both builds | Paired change |
| --- | ---: | ---: |
| Mean KLD | 0.071433 ? 0.003796 | 0 ? 0 |
| Top-1 agreement | 93.6941% ? 0.2556 pp | 0 ? 0 pp |
| PPL / BF16 PPL | 1.047053 ? 0.002719 | 0 |

The paired scorer reports errors for KLD and top-1. Equal row files give
identical PPL ratios for every paired resample as well.

## Evidence

The local validation archive `validation.tar.xz` contains the commands,
binary hashes, ABBA JSON, greedy outputs, paired scores, kernel logs and
a SHA-256 manifest for each set of 417 conversation files. Its SHA-256 is
`bdc0e892fdd88b17a504673326109f351818b7f71ad14868ba2d69075970bdf6`.
The raw WikiText rows are in `q35raw.tar.xz`, SHA-256
`4d52c0a006af1aba1cb447a306b765d213e560c1206f2bdc77bdd848a12bf72e`.
The raw Qwen4 conversation files remain on the benchmark host.

We built the Turing targets on Windows with CUDA 13.5 and Linux with CUDA 13.0.
We also built the combined SM120 targets on Linux. Only Linux SM75 ran the
model comparisons.

# Short-window drafting and FP16 attention on Turing

Measured 2026-12-13 on one Quadro RTX 8000 48 GB, 250 W limit, Linux,
CUDA 13.0.88, driver 620.70.10. The existing services stayed resident.
These are short screens against Sandstone at `bbd1fd5cc`. The draft-only
change is `eede54e88` and the combined change is `21c8198e0`.

## What changed

Basalt [034b14e48](https://github.com/jesdga95/basalt/commit/034b14e48)
fixes an unreachable lookup threshold. With `--spec 4`, the anchor leaves
room for three proposals. A reliable lookup can now skip the neural draft
when all three are present. It still needs at least 16 matching tokens
and an estimated success rate of at least 90%. The target model verifies
the proposed tokens.

The FP16 decode kernel adapts [33c18815a](https://github.com/jesdga95/basalt/commit/33c18815a),
[ec0ceb456](https://github.com/jesdga95/basalt/commit/ec0ceb456) and
[b076c5d46](https://github.com/jesdga95/basalt/commit/b076c5d46).
It overlaps the first cache reads and loads aligned queries four floats
at a time. At head width 256 a single segment can share a KV tile across
32 query rows when the split has at least four chunks and the GPU grants
49,664 bytes of dynamic shared memory. The new dispatch targets sm_75.

## Whole-engine results

We ran the native Qwen3.8-27B QUASAR NVFP4 pack with host embeddings,
FP16 KV, one slot, `--spec 4 --prompt-cache 0`, seed 42, greedy sampling
and 32 output tokens. The build used the README's 480-row prompt cutoff,
FFN cache and FP16 vision options.

For a short diagnostic we capped the first two fixtures in a scratch
build of `basalt-bench` at 32 tokens, set both temperatures to zero and
used a synthetic repetition in the conversation slot. Its token IDs were
`16,17,18,19,20,21,22,23,24,15,11,220` eight times followed by `16,17,18`.
The second fixture used the structured JSON prompt. Each process started
fresh with 4,096 context tokens. The repetition ran first, without a
separate warm-up. These numbers use the benchmark's own token accounting.

| Fixture | Build in run order | tok/s | ms/window | passes/s |
|---|---|---:|---:|---:|
| Repetition | Baseline 1 | 85.86 | 41.41 | 24.15 |
| Repetition | Combined 1 | 95.95 | 37.06 | 26.99 |
| Repetition | Combined 2 | 95.87 | 37.09 | 26.96 |
| Repetition | Baseline 2 | 85.54 | 41.57 | 24.06 |
| JSON | Baseline 1 | 72.69 | 40.02 | 24.99 |
| JSON | Combined 1 | 72.83 | 39.95 | 25.03 |
| JSON | Combined 2 | 72.68 | 40.03 | 24.98 |
| JSON | Baseline 2 | 72.40 | 40.18 | 24.89 |

Repetition gained 11.9%. JSON gained 0.3%, within the baseline spread.
Lookup depends on previous requests. The same repetition at the end of
a five-request sequence recorded no skips after another copy fixture
lost its match. All six runs of that sequence (baseline, draft only,
combined, combined, draft only, baseline) produced the same 160 greedy
token IDs. That separate client used a 4,032-token allocation.

One additional native pair used 9,216 context tokens and counted the 31
tokens after the first. The repetition recorded seven skips and went
from 369.6 to 333.7 ms. On an 8,291-token input with a repeated document
prefix and a JSON request, decode went from 445.8 to 438.0 ms across
nine windows, while prefill went from 7,645 to 7,662 ms. Total time was
effectively flat. All 96 output IDs in the pair matched. One pair gives
no estimate of run-to-run spread.

## Attention in isolation

CUDA events measured 128 calls after eight warm-ups for each shape,
with 24 query heads, four KV heads, width 256 and the first query at
capacity minus four. We warmed the GPU before measuring baseline, loads,
two tiles, combined and then the reverse order. An earlier cold screen
had inflated the first 4K baseline by about 22%. Times are means in
microseconds per call. Bandwidth counts one logical FP16 KV read.

| Capacity | Rows | Baseline | Loads | Two tiles | Combined | Combined GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 1 | 94.0 | 87.3 | 92.9 | 89.9 | 186.6 |
| 4,096 | 4 | 218.4 | 179.0 | 218.2 | 181.6 | 92.4 |
| 16,384 | 4 | 453.0 | 417.0 | 336.8 | 324.5 | 206.8 |
| 32,768 | 1 | 334.5 | 335.2 | 335.8 | 338.1 | 397.0 |
| 32,768 | 3 | 674.2 | 657.6 | 433.9 | 440.7 | 304.6 |
| 32,768 | 4 | 727.1 | 688.7 | 471.8 | 462.4 | 290.3 |

The largest four-row time reduction was 36.4%. Single-row 32K was 1.1%
slower. All nine shapes matched the baseline hashes across variants.
The 16K regression test checks graph capture, row position, window widths
and unaligned queries. Its frozen hash is `a9c9503e590eb1a3`. Maximum
absolute and relative differences from the original were zero. Against
the double-precision CPU reference the maxima were 4.29e-6 absolute
and 4.29e-4 relative with a 0.01 denominator floor. The existing FP16
and INT8 checks passed. The final header and comment cleanup preserved
the compiled sm_75 kernel instructions.

The next useful measurement is sustained multi-row decode on realistic
long prompts. These results do not update the llama.cpp comparison or
the earlier 256K measurement.

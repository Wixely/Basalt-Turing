# llama.cpp MTP versus Sandstone MTP

Measured 2026-12-08; review 2026-12-15. Owner: agent.

This compares MTP in both engines on one RTX 8000 at 250 W. The earlier
[53% to 58% result](turing-mtp-comparison.md) used non-speculative
llama.cpp. It does not describe this comparison.

## Configuration and provenance

Sandstone uses its qualified FP16-cache `--spec 2` path: one draft token
and up to two tokens per verification window. llama.cpp uses
`--spec-type draft-mtp` with maximum draft length one, then its default
maximum of three. Maximum length three permits up to four tokens per
verification window. The existing GGUF carries its MTP tensors; no
external drafter, model download or conversion is involved.

Each depth/fixture combination runs llama.cpp / Sandstone / Sandstone /
llama.cpp. Each fresh process serves three requests. Request zero is
kept as the cold result; requests one and two form the warm mean.
The first prompt token changes between requests to prevent reuse.
Both engines use context 4096, one running request, FP16 K/V, temperature
zero, seed 42, normal EOS handling and a 256-token generation cap.
The fixtures contain 39, 20 and 1954 input tokens. Decode throughput
counts the remaining 255 tokens after the first token.

Main matrices are GPU resident. Sandstone embeddings remain on the host;
there are no peer or offload tiers. The same idle Sandstone API, now
using the integrated MTP executable, remains resident for every run.
This differs from the older non-MTP comparison's idle API. Card clocks
are unlocked and each process starts below 50 C.

The measured native runtime source is `f3177f57`; executable SHA-256:
`0dbbde850d3c1eb5889c8d0a7885be4653a2eda0a88b32a4645233c29577e0b9`.
The existing C++ `warm-mtp` helper and engine are unchanged during the run.
llama.cpp is build 12977, commit `1579b0254`, image SHA-256:
`612cb22b23690341a28551b1c3d3401e7dd27d30cc66ec02b002e1a75c002081`.
The model pack, GGUF and native image checksums are pinned in the
[previous comparison](turing-mtp-comparison.md#configuration).
Both model file checksums are reverified after this benchmark.
Weights differ: NVFP4 in Sandstone and Q4_K_M in llama.cpp. These
measure the configured engines, with their respective continuations.

llama.cpp invocation, with `DEPTH` set to one or three:

```sh
llama-server --model GGUF --host 127.0.0.1 --port PORT \
  --ctx-size 4096 --parallel 1 --gpu-layers 99 --flash-attn on \
  --cache-type-k f16 --cache-type-v f16 --threads 8 --no-webui \
  --spec-type draft-mtp --spec-draft-n-max DEPTH --metrics
```

Native helper invocation and engine arguments:

```sh
warm-mtp ENGINE TOKENS OUTPUT_PREFIX
--model PACK --spec 2 --max-context 4096 --kv fp16 \
  --max-running 1 --prompt-cache 0
```

The [pinned llama.cpp documentation](https://github.com/ggml-org/llama.cpp/blob/1579b0254/docs/speculative.md)
describes `draft-mtp`. Response counters and per-position metrics
confirm drafting activity.

## Results

llama.cpp leads warm decode by 0.57% to 3.00% at matched maximum
verification width. With its default maximum of three draft tokens,
it leads by 6.37% to 9.96%. Differences are limited to these fixtures
and configurations; the smallest matched-width margin is under 1%.

| Fixture | llama max draft tokens | llama tokens/s | Sandstone tokens/s | llama lead |
|---|---:|---:|---:|---:|
| conv | 1 | 40.15 | 38.98 | 3.00% |
| prose | 1 | 39.85 | 39.38 | 1.20% |
| long | 1 | 40.12 | 39.90 | 0.57% |
| conv | 3 | 42.83 | 38.95 | 9.96% |
| prose | 3 | 41.82 | 39.31 | 6.37% |
| long | 3 | 42.83 | 39.89 | 7.37% |

Warm tokens/s in ABBA run order. Each entry averages requests one and
two within its process; cohort means then average the two processes.

| Fixture | Max draft | llama A1 | Sandstone B1 | Sandstone B2 | llama A2 |
|---|---:|---:|---:|---:|---:|
| conv | 1 | 40.1889 | 39.0219 | 38.9418 | 40.1168 |
| prose | 1 | 39.8793 | 39.4790 | 39.2801 | 39.8237 |
| long | 1 | 40.1280 | 39.9311 | 39.8627 | 40.1184 |
| conv | 3 | 42.8220 | 38.9831 | 38.9126 | 42.8353 |
| prose | 3 | 41.8438 | 39.3120 | 39.3120 | 41.7876 |
| long | 3 | 42.8813 | 39.9177 | 39.8649 | 42.7797 |

Cold first-request decode tokens/s, kept separate:

| Fixture | Max draft | llama A1 | Sandstone B1 | Sandstone B2 | llama A2 |
|---|---:|---:|---:|---:|---:|
| conv | 1 | 17.0769 | 39.4218 | 39.6270 | 16.4532 |
| prose | 1 | 17.0159 | 39.3701 | 39.3391 | 16.3371 |
| long | 1 | 16.3602 | 39.5220 | 39.4371 | 16.0930 |
| conv | 3 | 17.0848 | 39.6609 | 39.5563 | 16.7320 |
| prose | 3 | 16.6204 | 39.3391 | 39.3367 | 16.7040 |
| long | 3 | 17.7771 | 39.4267 | 39.4364 | 17.6674 |

llama.cpp's large first-use overhead remains unexplained. Its cold
decode rates are 16.09 to 17.78 tokens/s, whereas native cold decode
remains 39.34 to 39.66. These decode rates exclude prompt evaluation
and engine startup. No startup or complete-TTFT speedup is inferred.

## Activity, repeatability and variation

All 72 ABBA requests emit 256 tokens and finish at the length cap.
llama.cpp reports zero prompt reuse, with positive offered and accepted
draft counters in every request. Its metrics show positive acceptance
at position zero for depth one and positions zero, one and two for
depth three. Sandstone's complete output token IDs match between
repeats and across the two depth cohorts. llama.cpp's complete response
text matches between repeats within each setting.

Warm llama.cpp draft acceptance aggregates its four warm requests;
native window counts are listed in B1-request-1/B1-request-2/
B2-request-1/B2-request-2 order. The counters have engine-specific
boundaries and are not assumed to be interchangeable.

| Fixture | Max draft | llama accepted/offered | Native windows |
|---|---:|---|---|
| conv | 1 | 452/564 (80.14%) | 147/147/147/147 |
| prose | 1 | 448/568 (78.87%) | 145/146/145/148 |
| long | 1 | 458/560 (81.79%) | 142/138/142/138 |
| conv | 3 | 632/1154 (54.77%) | 147/147/147/147 |
| prose | 3 | 622/1178 (52.80%) | 145/148/145/148 |
| long | 3 | 636/1146 (55.50%) | 142/138/142/138 |

The matched-width native prose request uses 146 windows in B1 versus
148 in B2 despite identical emitted tokens. The cause of this drafting
variation is unisolated; both runs are retained in the mean. It makes
small throughput differences less conclusive. Native raw records also
retain ms/window, accepted/offered counts and passes/s.

Against the earlier same-input non-MTP llama.cpp responses, 16 of the
18 request/depth combinations change text. This comparison therefore
does not establish greedy identity between llama.cpp's speculative
and non-speculative paths. The cause and any quality cost are
unmeasured; the speed comparison preserves each engine's actual output.

The 768 two-second GPU samples retain a 250 W limit with neither
software nor hardware thermal slowdown. Peak sampled temperature is
52.47 C and peak sampled GPU memory is 34603 MiB. Process cooldown and all
raw timing observations remain in the evidence.

## Evidence

Private archive `llama-mtp-evidence.tar.xz` SHA-256:
`1a1411ed5ba413dc2381ec491ec2214def3ffc920b8ed0d317f5ddd63821e537`.
Its off-machine copy and all 183 manifest entries are verified. It
contains the exact `llama-mtp-depth-comparison.sh` driver, pilot,
help output, helper source, prompt inputs, all raw responses/protocol,
per-position metrics, GPU samples, validation summary and calculation
source. Input/final hashes confirm unchanged native engine and helper.
The API container configuration hashes match before and after;
health remains loaded. Only the API container remains from this work,
with no downloaded images or second model pack.

## Scope

The available Sandstone forced-decode quality and greedy-identity evidence
is in its [MTP precision report](../precision/turing-mtp.md). This
comparison does not score llama.cpp against the BF16 reference or make
a quality-equivalence claim across weight quantizations. Native prefix
timing excludes the last prompt token and first selection, so it cannot
be compared directly with llama.cpp prompt time as full TTFT.

Owner TBD: evaluate larger MTP verification windows in Sandstone with
parity and quality checks, then compare both engines at 256K. These
4096-capacity runs do not establish 256K MTP performance, long-context
semantics, concurrency or Windows runtime support.

# Turing real-model checks

Status: 2026-12-07. Review: 2026-12-14. Owner: implementation agent.

Sandstone loads Qwen3.8-27B on the RTX 8000 and generates text with drafting
and vision disabled and an FP16 cache. The default KV pool also runs.
Full quality validation and the target of beating installed Qwen remain
open. Windows execution remains unverified.
Benchmark runs use the cached CUDA 13 container with a read-only model
mount and networking disabled. The existing Python API server also runs
with this engine and pack. Model discovery reports the loaded text model;
completion and chat requests pass, with the chat smoke request returning
exactly "Paris". Serving uses one slot, context 4096 and an FP16 cache,
with drafting and vision disabled. The tested service binds to loopback.
Its temporary container removes itself on exit and has no restart policy.

## Model and command

The model is the upstream
[QUASAR native pack](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt),
revision `10c9a90e0bf9e0809c37ae439c735647b835b74e`,
21,149,505,930 bytes. Its verified SHA-256 is
`5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba`.
It is downloaded directly into one file, with no second model-cache copy.
The existing GGUF stays unchanged.

The pack has 64 main layers and 248,320 vocabulary entries. The loader
places 15,014,078,016 bytes of weights on the card and the 2,542,796,800-byte
BF16 embedding in mapped host memory. The file also carries optional
drafter and vision tensors, which this test leaves unused.

```sh
bin/basalt --model PACK.basalt --tokens-file input.tokens --spec 1 \
  --max-context 4096 --kv fp16 --max-running 1 --max-new 32
```

`input.tokens` contains `760,6511,314,9338,369`, the raw prompt
"The capital of France is". The existing GGUF and native pack tokenizers
produce the same ids. The native run generates 32 tokens, starting
"Paris", and its full generated text matches the installed GGUF engine's
output on this prompt. This short agreement is a smoke check.

## BF16-reference smoke check

```sh
bin/basalt-bench --model PACK.basalt --engine bin/basalt \
  --kld 2 --kld-t 1 --kld-base first2.prefix.kld --spec 1 \
  --logs quality-logs --power-label 250W -o json \
  -- --kv fp16 --max-context 4096 --max-running 1
```

The reference comes from
[the published Qwen BF16 base](https://huggingface.co/datasets/jesdga/basalt-kld-bases),
revision `50798d4037e351269c35ef0bd4677ecfd7080b63`. To bound disk use,
the test downloads its first 253,495,300 bytes: the unchanged header, all
100 chunks' token ids and the first two chunks' distribution rows.
Header values are context 512, vocabulary 248,320 and chunk count 100.
The benchmark explicitly requests only two chunks, positions 256 to 510
of each, for 510 scored positions.

This prefix has SHA-256
`a0261efd98ca77def0cc059c239ee32e6162c8682e5afb72fcbe866e37f4668b`.
The full published reference's SHA-256 is
`9ffb3bd9ca44bd10b7fbf1f52b6691aad929778704299f084e65fdd19e482f30`;
the full file was not downloaded or verified. The prefix uses about
242 MiB of disk instead of the full 12.7 GB.

| Measure | Observed value |
|---|---:|
| Mean KLD | 0.0201863 |
| Median KLD | 0.00686938 |
| Top-1 agreement | 93.1373% |
| PPL | 6.0300 |
| BF16 PPL on the same rows | 6.04681 |

These are two-chunk results with substantial sampling uncertainty.
The full 100-chunk wikitext gate and chat quality suite remain pending.
The published chat-reference dataset currently covers other
models; a matching 27B chat reference is still needed for that suite.

## Performance and evidence

At 250 W, the first native short-prompt run reads four prompt tokens in
644 ms, completes its prompt work in 774 ms and generates 32 tokens with
31 subsequent decode steps in 3,658 ms, about 8.5 decode steps/s.

The installed GGUF baseline uses llama.cpp commit `1579b0254`, build
12977, with the same five input ids, 32 generated tokens, one slot,
context 4096, FP16 K/V, Flash Attention and all model layers offloaded.
Its three requests report 25.21, 25.34 and 25.36 decode tokens/s at 250 W.
The first prompt takes 17.66 seconds; later prompts take 123 to 126 ms.
This first-use overhead needs separate accounting from steady decoding.
The native engine is currently slower. This comparison uses different
quantizations and is an initial baseline, with no speedup claim.

For the NVFP4 unrolling change alone, a complete-engine ABBA run compares
baseline `9fb4b74495ed1868c5dfa6e2b428bfa9d1b7580a` and candidate
`d9763b7de47a48f44284664af084e13147f3b9db`. Both use the same native pack,
command above, dense weights on one card and no expert tiers, at 250 W.
Every run starts a fresh process. Times exclude model loading and include
the 31 decode steps after the first token, for 32 generated tokens.

| Run order | Build | Prompt ms | Decode ms |
|---|---|---:|---:|
| A1 | Baseline | 782 | 4629 |
| B1 | Candidate | 748 | 3797 |
| B2 | Candidate | 768 | 3818 |
| A2 | Baseline | 794 | 4683 |

Mean decode time falls from 4,656 to 3,807.5 ms, an 18.2% reduction.
All four generated token streams are identical. These results validate
the change against the previous Sandstone kernel; the installed GGUF
engine remains faster. Eight- and sixteen-way unrolling also preserve
the frozen kernel fingerprint but regress the matrix timings, so the
four-way implementation remains selected.

The subsequent [NVFP4 lookup change](turing-decode-table.md) reduces
short-request decode time by another 13.9% and retains identical token
streams and paired quality rows. The API runs that candidate and passes
its model-discovery and chat smoke checks. Sustained tests reach software
thermal slowdown near 82 C; their timings do not qualify throughput.

The model-format dry run, tokenizer agreement, native text, benchmark JSON,
API requests and responses, reference prefix provenance and engine logs
are retained outside the repository. Temporary containers use `--rm` and
cached images. Existing
deployment services and their data remain untouched.

Next actions, owner agent: improve the NVFP4 decode implementation behind
the shared matrix interface and extend reference coverage. Re-run matched
quality and ABBA checks before selecting a numerically different path.
Owner user: check cooling and chassis airflow before sustained validation.

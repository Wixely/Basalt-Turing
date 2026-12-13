# Turing 256K context comparison

Measured 2026-12-08. Review 2026-12-15. Owner: agent.

Sandstone completes the 256K timing fixture in 965.40 seconds per cold
request, versus 1124.04 seconds for llama.cpp, using 14.11% less time.
Prompt processing through the first token takes 98.15% of Sandstone's
request time. Long-context quality remains unverified.

## Configuration

Both engines use one RTX 8000 at 250 W, unlocked clocks, FP16 K/V,
context 262144, one running request and all dense weights on the GPU.
There are no expert tiers, drafting, vision or prompt reuse. The idle
Sandstone API is stopped during measurement and restored afterward.
Other services are left alone. Previous 4K measurements kept an idle API
resident, so these sessions do not isolate context length alone.

The repeated-document fixture extends the existing long prompt inside
its user message while preserving its final instruction and assistant
prefix. Both engines receive identical pretokenized input: 261880 tokens,
followed by 256 generated tokens. Eight positions remain reserved because
the shared serving layer requires prompt + output + 8 <= context.
An initial exact-boundary request was refused before prompt processing;
its evidence is retained separately from the four successful runs.

Sandstone uses the exact combined binary from the
[final comparison](turing-final-comparison.md), SHA-256
`66a283812558b8d3f3b4df80098d6d1135797cc842457333126f5e394f2dc44c`.
The model and immutable image identities follow the
[configuration and provenance](turing-comparison.md#configuration-and-provenance).
Native NVFP4 and llama.cpp Q4_K_M weights differ. llama.cpp is build 12977,
commit `1579b0254`. This compares those two engine configurations.

Native arguments are `--spec 1 --max-context 262144 --kv fp16
--max-running 1 --prompt-cache 0`, plus the model path. llama.cpp uses
`--ctx-size 262144 --parallel 1 --gpu-layers 99 --flash-attn on
--cache-type-k f16 --cache-type-v f16 --threads 8 --no-context-shift
--no-webui`, plus the model and loopback listener. Its batch defaults are
2048 logical tokens and 512 physical tokens. Native prompt chunks are
4096 tokens. Temperature is zero, seed 42, normal EOS handling.

## Stage timings

Seconds, in ABBA order. Every process handles one cold request; filesystem
caches are retained. Startup includes container launch through readiness,
observed by polling every 200 ms. Request timing starts afterward.

| Stage | Sandstone A1 | llama.cpp B1 | llama.cpp B2 | Sandstone A2 |
|---|---:|---:|---:|---:|
| Startup to ready | 16.483 | 31.911 | 31.487 | 16.884 |
| Request to first token | 948.219 | 1096.453 | 1097.736 | 946.776 |
| Remaining 255 output tokens | 17.904 | 26.822 | 27.064 | 17.898 |
| Total request | 966.123 | 1123.275 | 1124.801 | 964.674 |

| Stage | llama.cpp mean | Sandstone mean |
|---|---:|---:|
| Startup to ready | 31.70 | 16.68 |
| Prompt processing and first token | 1097.09 | 947.50 |
| Remaining 255 output tokens | 26.94 | 17.90 |
| Total request | 1124.04 | 965.40 |
| Startup plus request | 1155.74 | 982.08 |

These are observed client spans: native IPC versus streamed HTTP on
loopback. Tokenization and fixture construction are excluded from both.
Native prefix timing excludes the final prompt token and first selection;
it is retained in the evidence but not substituted for complete TTFT.
Cold first-use work is included. The earlier unexplained llama.cpp cold
decode overhead prevents treating this decode difference as a steady-state
throughput gain.

Every request has the expected input/output counts, zero prompt reuse and
no truncation. Native reports 255 subsequent decode windows. Each engine's
two runs reproduce its own complete 256-token sequence. Outputs differ
between engines. Total request spread is 0.15% for Sandstone and 0.14%
for llama.cpp; two samples per engine do not establish wider coverage.

Telemetry contains 2128 two-second samples, peaks at 55.22 C and reports
250 W throughout. All samples at 100% GPU utilisation report 1620 MHz.
Peak VRAM use is 33087 MiB. Sub-sample clock changes are outside coverage.

## Evidence and next work

Private evidence uses `context-256k-*`: exact driver sources and commands,
input tokens, raw protocol and SSE streams, engine logs, stage measurements,
validation, hashes and telemetry. Both model checksums remain unchanged.
The off-machine `context-256k-evidence.tar.xz` has SHA-256
`232bc9459101230d7961690a53037f4318392c6314bc37762d7daabe15dbf5c3`.
Its archive checksum and all 81 input checksums verify. Private service
configuration and model payloads are excluded.

The original API configuration, host settings and executable are restored
and checked healthy at context 4096. All benchmark containers use automatic
removal; no benchmark containers remain and no shared pruning is performed.

The [256K prefill profile](turing-256k-prefill.md) identifies attention as
60.33% of prefix GPU time and records the next experiment. Long-context
quality, concurrency and Windows verification remain pending, owner TBD.

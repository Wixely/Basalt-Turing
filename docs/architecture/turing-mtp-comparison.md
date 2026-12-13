# Sandstone MTP versus non-speculative llama.cpp

Measured 2026-12-08; review 2026-12-15. Owner: agent.

At 250 W on the RTX 8000, Sandstone with two-token MTP generates
38.8 to 39.8 tokens/s across three fixtures. The installed llama.cpp
configuration generates 25.2 to 25.4 tokens/s after its first request.
Speculative decoding is disabled in this llama.cpp baseline; Sandstone
uses two-token MTP. These results do not compare MTP in both engines.
These are configured-engine comparisons: Sandstone uses its NVFP4
pack and llama.cpp uses Q4_K_M weights. Output sequences can differ.
See the [comparison with MTP in both engines](turing-llama-mtp.md) for
the measured speculative llama.cpp baseline.

## Configuration

Each fixture runs llama.cpp / Sandstone / Sandstone / llama.cpp, with
three requests per fresh process. Request zero is cold; requests one
and two form the warm mean. Each emits 256 tokens with normal EOS
handling; no run reaches EOS early. Decode rates count the remaining
255 tokens after the first token. Prompt reuse is disabled, capacity
is 4096, KV is FP16, and one request runs at a time. Main matrices
are entirely on GPU; host embeddings and no offload tiers on Sandstone.
The existing idle API remains resident throughout all runs.
All 416 telemetry samples retain the 250 W limit with neither software
nor hardware thermal slowdown. Peak sampled temperature is 53.44 C.

Sandstone executable SHA-256:
`0dbbde850d3c1eb5889c8d0a7885be4653a2eda0a88b32a4645233c29577e0b9`.
Pack SHA-256:
`5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba`.
llama.cpp build 12977, commit `1579b0254`, cached image SHA-256:
`612cb22b23690341a28551b1c3d3401e7dd27d30cc66ec02b002e1a75c002081`.
GGUF SHA-256:
`e11441c6ceb9c824e86ac14bd6bdf47a67342da598e7a725e12a7fc6c3223311`.
The temporary llama.cpp server and Sandstone subprocesses use cached,
automatically removed containers. Existing model data and services are
preserved. The card cools below 50 C before each process.

## Results

Warm decode tokens/s, ABBA run order; each entry averages requests one
and two within that process:

| Fixture (input tokens) | llama A1 | Sandstone B1 | Sandstone B2 | llama A2 | Mean gain |
|---|---:|---:|---:|---:|---:|
| conv (39) | 25.3926 | 38.8507 | 38.8394 | 25.4022 | 52.95% |
| prose (20) | 25.3926 | 39.2293 | 39.1998 | 25.4300 | 54.32% |
| long (1954) | 25.1763 | 39.8711 | 39.8123 | 25.1938 | 58.20% |

Cold first-request decode tokens/s, kept separate:

| Fixture | llama A1 | Sandstone B1 | Sandstone B2 | llama A2 |
|---|---:|---:|---:|---:|
| conv | 13.3408 | 39.5251 | 39.4975 | 13.5202 |
| prose | 13.6539 | 39.2858 | 39.2489 | 13.3076 |
| long | 13.0889 | 39.4474 | 39.3792 | 13.5330 |

llama.cpp cold prompt evaluation takes 26.46 to 29.95 seconds and
cold decode 18.68 to 19.48 seconds. The cause of this first-request
overhead has not been isolated. Warm prompt evaluation is about
146 to 169 ms for short fixtures and 2.83 to 2.86 seconds for long.
Sandstone's recorded prefix excludes the last prompt token and first
selection, so its prefix field is not a comparable full TTFT measurement.
No prefill or startup speedup is inferred from those fields.

Raw evidence is `mtp-llama-comparison-*` and `warm-mtp.cpp` in the
private cache/MTP archive: full command driver, configuration, per-request
responses and protocol, input/final hashes, cooldown and GPU samples.
The helper records window counts and passes/s as well as output rates.
The [MTP precision report](../precision/turing-mtp.md) contains the
same-weight baseline comparison and forced-decode quality gate.
The archive's off-machine copy and all 662 manifest entries are verified;
its SHA-256 is
`d3b8ec40e22b9a1489b926939f66644275406f444724d53dd63673db45c16467`.
The companion input archive preserves all 15 prompt/token inputs,
including the full 256K token sequence. Its SHA-256 is
`b78a88ef1fa32cbc8c24eecee3ab429aa46a961991c5924d46c9a1fad61ceb2c`;
its off-machine copy and all input checksums are verified.

Owner TBD: repeat with equivalent weight quantization if making a
kernel-only engine comparison, then measure MTP at 256K and with
concurrent requests. These short runs do not establish those results.

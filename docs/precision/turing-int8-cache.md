# Turing INT8 KV cache

Measured 2026-12-08; review 2026-12-15. Owner: agent.

`--kv int8 --spec 1` provides a memory option for Qwen3.8-27B on the
RTX 8000. FP16 remains the default. INT8 reduces cache storage but slows
decode and changes numerics. Drafting with this cache is rejected.

## Implementation and provenance

K and V use signed bytes with one FP16 scale per 64 values. The packed
half2 converter uses byte permutation and an exact bias subtraction.
Prefill dequantizes one layer's cache into reused phase workspace, then
calls the existing FP16 tile stage. Quantized dense inference also rounds
queries and attention output through BF16. The Blackwell stage is unchanged.

At capacity 262144, 16 attention layers, four KV heads and width 256,
FP16 KV payload is 16 GiB; INT8 plus scales is 8.25 GiB, saving 48.4375%.
The transient decoded layer needs 1 GiB at this capacity. Workspace,
weights and other allocations make total GPU savings smaller.

Baseline and candidate below use one frozen executable, differing only
in `--kv fp16` versus `--kv int8`. Executable SHA-256:
`dd19510c30a0a329a7fef2a03234996655ad1ae6fe9b51bb53578ca392c12f53`.
Its source patch is `int8-cache-v2.patch`, based on `9033c730`, committed
as `fd36d8c0`.
Normal integration SHA-256:
`0dbbde850d3c1eb5889c8d0a7885be4653a2eda0a88b32a4645233c29577e0b9`.
The integration's two-chunk INT8 bridge reproduces all 510 corresponding
rows from the full gate. The default FP16 path reproduces all 25,500
baseline rows. The extracted FP16 prompt entry is byte-identical across
the change; Blackwell PTX is also identical. Runtime support on Blackwell
and Windows has not been established by these checks.

Model SHA-256:
`5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba`.
BF16 wikitext reference SHA-256:
`9ffb3bd9ca44bd10b7fbf1f52b6691aad929778704299f084e65fdd19e482f30`.
All measurements use Linux, CUDA 13.0.88, one RTX 8000 at 250 W,
main matrices entirely on GPU, host embeddings, and no peer or offload tier.

## Parity and kernel cost

All 16,252,928 combinations of signed finite half scales and byte codes
match the CPU half-bit reference. Attention checks cover CPU-double
references, BF16 IO, pooled and far strides, variable windows, graph
capture and dynamic position. Equivalent rounded FP16 caches produce
identical complete microbench output hashes.
Against CPU double, maximum absolute prompt/decode errors are
0.0000203573579/0.0000519205862; maximum relative errors with a 0.01
floor are 0.00175969364/0.00519205862.

ABBA milliseconds per call, FP16 / INT8 / INT8 / FP16. Decode uses one
row; prompt uses 4096 rows ending at the listed capacity. The idle FP16
API remains resident. Decode repeats 32 times; prompt repeats four times.

| Capacity | Operation | A1 | B1 | B2 | A2 |
|---:|---|---:|---:|---:|---:|
| 4096 | Decode | 0.091161 | 0.102322 | 0.102208 | 0.090653 |
| 4096 | Prompt | 6.226840 | 6.050280 | 6.046200 | 6.222448 |
| 32768 | Decode | 0.334599 | 0.383745 | 0.383807 | 0.335201 |
| 32768 | Prompt | 95.622658 | 91.679230 | 92.493607 | 95.109619 |
| 262144 | Decode | 2.258558 | 2.414775 | 2.414891 | 2.246726 |
| 262144 | Prompt | 812.333069 | 779.729248 | 779.834412 | 810.050903 |

At 256K, mean decode costs 7.20% more; prompt costs 3.87% less.
Logical KV bandwidth is 475.41/229.28/229.26/477.91 GB/s for decode;
prompt is 32.23/33.58/33.57/32.32 logical attention TFLOP/s.
These count useful operation bytes/work, not measured DRAM traffic.
The changed attention translation unit's nvcc phase times sum to 7.985 s.

## Full paired wikitext gate

The gate covers 100 chunks of 512 tokens, 25,500 scored rows, through
decode at context 4096, one running request and no prompt cache.
This is the available wikitext reference; the matching chat-suite
reference and semantic 256K quality gate remain pending, owner TBD.

```sh
basalt-bench --model PACK --engine ENGINE --fixtures data/bench \
  --kld 100 --kld-t 1 --kld-base REFERENCE --spec 1 \
  --logs LOGDIR --power-label 250W -o json -- \
  --kv CACHE --max-context 4096 --max-running 1 --prompt-cache 0
```

Intervals are percentile 95% intervals from 2000 whole-chunk bootstrap
draws, seed 42. The archived C++ scorer preserves the calculation.

| Metric | FP16 | INT8 |
|---|---|---|
| Mean KLD | 0.0227748436 [0.02110758034, 0.02471264116] | 0.02290786318 [0.02119789399, 0.02484958037] |
| Top-1 agreement % | 93.34117647 [92.98823529, 93.6745098] | 93.36470588 [93.00784314, 93.69803922] |
| PPL / BF16 | 1.012827519 [1.009060737, 1.016851617] | 1.01281178 [1.008983009, 1.016992485] |

Paired KLD difference is +0.0001330195803
[-0.00001521858382, 0.0002983982313]; top-1 difference is
+0.02352941176 percentage points [-0.09803921569, 0.137254902].
Candidate/baseline PPL is 0.9999844606 [0.9994716454, 1.000531805].
Aggregate differences fall within the paired intervals. The worst KLD
at chunk 80, position 380 increases from 6.030184 to 7.060660; rows above
one increase from 14 to 15. This cache is not claimed lossless.

## Engine ABBA and 256K stages

Standard `basalt-bench -t conv -p 2048 -r 1`, seed 42, context 4096,
one request, no prompt cache, FP16 / INT8 / INT8 / FP16:

| Metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| ms/window | 34.5546 | 34.7559 | 34.7628 | 34.5813 |
| passes/s | 28.9397 | 28.7721 | 28.7664 | 28.9173 |
| Output tokens | 1072 | 1200 | 1200 | 1072 |
| Stop reason | stop | length | length | stop |
| 2110-token prefill ms | 3221 | 3221 | 3220 | 3222 |

INT8 changes the continuation and stopping point consistently across both
repeats. These normalized rates also cover different continuations; use
the controlled kernel test to isolate cache cost. Raw total decode times
cannot be treated as matched completion latency.

The full-context ABBA uses capacity 262144, 261880 input tokens,
261879 prefix tokens and 256 generated tokens. The API is stopped for
all four runs and its exact container configuration is restored afterward.
No prompt reuse occurs. Times are seconds:

| Stage | FP16 A1 | INT8 B1 | INT8 B2 | FP16 A2 |
|---|---:|---:|---:|---:|
| Engine startup | 16.220 | 15.071 | 16.166 | 49.708 |
| Prefix | 769.633 | 756.124 | 756.558 | 770.069 |
| First token from request | 769.761 | 756.237 | 756.671 | 770.196 |
| Remaining 255 tokens | 17.927 | 19.232 | 19.233 | 17.905 |
| Whole request | 787.688 | 775.469 | 775.904 | 788.100 |
| Sampled peak GPU memory, MiB | 33087 | 25871 | 25871 | 33087 |

TTFT includes prefix; stages must not be added as independent costs.
Startup excludes Docker launch. A2 startup is an unexplained outlier,
consistent with earlier loader variability; no startup gain is claimed.
Mean prefix falls 1.75%, request falls 1.55%, and decode rises 7.35%.
Within each cache format the complete generated token sequences repeat
exactly. FP16 also matches the earlier shared-address baseline sequence.
This establishes repeatability and capacity, not long-context semantics.
Telemetry peaks at 60.41 C and 33087 MiB, with 250 W throughout and
neither software nor hardware thermal slowdown reported.
The sampled peak falls by 7216 MiB (7.047 GiB), or 21.81% of total GPU
usage, including weights and scratch. This differs from KV payload savings.

Raw evidence prefixes: `int8-cache-v2-*`, `int8-v2-native-*`,
`int8-v2-context-*`, `int8-v2-blackwell-*`, and `cache-mtp-final-*` in
the private cache/MTP evidence archive. It includes scripts, exact
commands, frozen source, resource/PTX reports, raw rows and telemetry.
The archive SHA-256 is
`d3b8ec40e22b9a1489b926939f66644275406f444724d53dd63673db45c16467`;
its off-machine copy and all 662 manifest entries have been verified.

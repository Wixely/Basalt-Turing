# Turing four-bit experiments, 2026-12-22

These measurements use a single Quadro RTX 8000 at **250 W**, Linux x86-64,
CUDA 13.0.88, and Qwen3.8-27B-QUASAR-NVFP4. The model file was read-only.
The dense path already runs NVFP4 weights against Q8_1 activations with DP4A.
The default build uses the revised four-token loop schedule. A separate
opt-in trial packs the scale plane during loading. Qwen4's expert kernels
use another path.

## Related measurements

- [Reading packed weights during prefill and generation](turing-format-trials/reader.md)
- [Reusing system prompts across chats](turing-format-trials/cache.md)
- [Scale conversion, compression, context and speculative decoding](turing-format-trials/results.md)
- [Faster verification and branching conversations](turing-format-trials/verification.md)

## What can round-trip?

The existing [plane converter](../../include/basalt/kernels/nvfp4_planes.hpp)
can move between Basalt NVFP4 planes and 36-byte NVFP4 blocks with no rounding.
It needs a scratch copy. We tested two ways to reduce storage further.

* **Scale planes.** The [CPU test](../../tests/kernels/turing/nvfp4_repack.cpp)
  packs 128 scales at a time. If their range fits six bits, it writes 96 bytes
  of offsets followed by the minimum. Otherwise it writes 112 bytes of seven-bit
  values and a marker. A plane with high bits set or an incomplete group stays
  raw. The code plane and tensor multiplier never move.
* **Fixed-width GPU layout.** The layer-zero gate and down matrices had scales
  in 64 through 126. A fixed bias of 64 lets us pack 128 scales and their
  E2M1 codes into 1,120 bytes instead of 1,152. The host converted the buffer
  forwards and backwards in place. The GPU read that layout directly.
  Four-token throughput was about 3% lower on both matrices. A separate
  uncompressed GPU tile permutation also reversed exactly.

In the scale-plane test the caller keeps the original capacity and remembers
the packed length. Packing moves forward, expansion moves backward, and each
uses a 128-byte temporary. We overwrote the unused tail before expanding.
All **400** NVFP4 planes matched their original bytes after expansion.
The scale payload shrank from 1,520,435,200 to 1,152,227,920 bytes, saving
351.15 MiB or 2.69% of the NVFP4 tensor bytes. Only 1,445 groups needed seven
bits. The group codec keeps the original allocation. The loader trial below
uses fixed-width scales per matrix to reduce the allocation itself.

The test runs without arguments on synthetic data. To check a model, pass the
pack path as the only argument and supply one whitespace-separated record per
plane on standard input. Each record contains the absolute byte offset of the
scale plane, the number of scales and the tensor name. For type 45, add
`rows * columns / 2` to the tensor's absolute start and read
`rows * columns / 16` bytes. The archive includes the manifest generator.

## Alternatives with rounding

We took the first feed-forward gate (17,408 × 5,120) and down (5,120 × 17,408)
from the pack and used seeded synthetic activations. These are isolated matrix
experiments. RMS error here is the norm of the difference divided by the norm
of the original. It does not measure language quality.

| Decode format | Gate weight error | Down weight error | Four-token throughput vs NVFP4, gate / down |
| --- | ---: | ---: | ---: |
| MXFP4, one power-of-two scale per 32 | 11.38% | 11.46% | 0.985× / 1.004× |
| Signed INT4, rescaled per 16, Q8 activations | 11.65% | 11.64% | 1.037× / 0.919× |

MXFP4 gained about 5% at one token. At four tokens that gain disappeared.
The MXFP4 prototype chose the smallest power-of-two scale covering the block
peak. The INT4 prototype mapped the original levels to the nearest signed
level in −7 through 7. Both mappings can merge distinct original values.
Restoring the original bytes requires additional information. For a model
quality comparison, quantize directly from the floating-point checkpoint.

## Native INT4 prefill

The prefill prototype uses Turing's signed INT4 `m8n8k32` instruction.
It quantizes weights and activations in groups of 32. We timed activation
packing and multiplication together. The table shows µs per call, averaged
over two measurements per method, with the weights already resident.

| Matrix | Tokens | NVFP4 MMQ | Cached FP16 | INT4 |
| --- | ---: | ---: | ---: | ---: |
| Gate | 128 | 857.95 | 564.65 | 441.80 |
| Down | 128 | 686.45 | 587.40 | 564.15 |
| Gate | 512 | 3276.85 | 1516.35 | 1778.15 |
| Down | 512 | 2554.10 | 1513.75 | 1733.10 |

INT4 was faster on the short prompts and slower than cached FP16 at 512.
The cached measurements use one 170 MiB FP16 matrix. They apply only to
cache hits. The gate MMQ time at 128 varied from about 699 µs in the
uncached comparison to 858 µs in the cached comparison. We did not isolate
the cause. Memory placement and GPU clocks are possible contributors.
Use the paired measurements within a run.

The INT4 outputs differed from NVFP4 MMQ by 14.24–14.28% relative RMS.
Across 80 sampled outputs per case, max absolute error versus double
accumulation of the quantized operands was 0.00982 and max relative
error was 0.0000201. The large difference from NVFP4 comes from changing
the operands. We left INT4 prefill, MXFP4 and integer-weight decode in
the experiment archive. None ran as a model or passed a BF16 quality gate.

## Four-token NVFP4 schedule

We unrolled the weight loop four times when processing four tokens together.
All other widths retain their previous schedule. The reduction order, stored
weights and activation precision stay the same. In the gate and down product
microbenchmarks, a four-token call fell from 116.07 to 109.88 µs and from
117.00 to 112.46 µs, respectively. The new times correspond to 456 and
446 GB/s counting the 50,135,040 weight bytes once per call.

A is the engine in `b0c730609`. B changes only
`src/kernels/cuda/turing/nvfp4_blocks.cu` to Git blob
`449419321be938ca919e72e8e0252555b3b7348b`. The benchmark host's build trees
were `149ab6adcd18c1a528a9ad9aeacdb85192066156` and
`ba0e6820ad703dbb745899bd1a3de81f740719e0`. The local integration report
was absent from those trees. A reused the verified engine from the
[upstream comparison](../precision/turing-upstream-20261221.md).
Both builds used the same SM75 Release settings, prompt threshold and FFN cache.
The model is dense, with no expert tier. Each run started a fresh engine.

```sh
basalt-bench --engine ENGINE --model Qwen3.8-27B-QUASAR-NVFP4.basalt \
  --fixtures data/bench -t conv -p 2048 --spec 4 --seed 42 -o json --logs RUN -- \
  --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0
```

| Order | Tokens/s | Decode ms | ms/window | Passes/s | Prefill ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 57.5450 | 18628.9 | 46.1111 | 21.6867 | 1997 |
| B1 | 57.9920 | 18485.3 | 45.7557 | 21.8552 | 2000 |
| B2 | 57.8849 | 18519.5 | 45.8403 | 21.8148 | 2004 |
| A2 | 57.1904 | 18744.4 | 46.3970 | 21.5531 | 2007 |
| B3 | 57.9879 | 18486.6 | 45.7589 | 21.8537 | 2000 |
| A3 | 57.3950 | 18677.6 | 46.2317 | 21.6302 | 2003 |
| A4 | 57.1672 | 18752.0 | 46.4158 | 21.5444 | 2002 |
| B4 | 57.9300 | 18505.1 | 45.8047 | 21.8318 | 2011 |

Mean decode rose 1.09%, from 57.3244 to 57.9487 tokens/s. Mean prefill
took 2,003.75 ms versus 2,002.25 ms for A. Draft proposals varied between
1,076 and 1,103. All runs accepted 668 drafts and stopped after 1,072
tokens in 404 windows. A4 took 35 seconds to load weights while a test
build was running. Load time is outside the decode measurement. The
first four runs alone show a 1.00% gain.

Product and SwiGLU hashes matched at all five tested shapes. Maximum
absolute and relative differences from A were zero for those outputs.
Against the CPU double reference with packed activations the gate product
had max absolute error 1.67e-6 and relative error 9.79e-7. The down product
had 2.96e-6 and 7.85e-6, respectively. Prefix, position and graph replay
checks passed. Ten separate greedy prompts matched across all 576 generated
tokens. The engine change did not alter numerical results in these tests.

## Evidence

The local archive `build/format-lab/format-trials.tar.xz` contains the
experimental kernels, commands, binary hashes, all eight engine results,
greedy tokens, scale counts and parity logs. Its SHA-256 is
`14e62f38d824c06264307fecc8190ebec441cf4b5d1c96c40d99572ae9a6cab2`.
The archive excludes the model weights. All 23 tests in the Turing suite
passed on Linux. On Windows we built both affected targets with CUDA 13.5
and ran the CPU scale test.

## Packing scales during loading

Configure the single-GPU Turing Qwen build with
`-DSANDSTONE_TURING_PACK_SCALES=ON`. The option defaults to off.
The loader scans the read-only scale planes of dense transformer blocks.
It stores six-bit offsets from the minimum for 351 matrices and seven-bit
scales for 49. Scales with the high bit set keep their original format.
The E2M1 codes and FP32 multipliers stay unchanged.

Decode reads the packed weights directly. FP16 prefill unpacks pairs
as it converts them to half precision. The first implementation used the FP16
operand buffer to reconstruct one ordinary NVFP4 matrix for MMQ.
The direct MMQ reader below replaces that step. The loader stages
the packed scales in host memory until the transfers finish, about 1.08 GiB
for this pack. The preflight estimate still assumes full-sized weights.
No files on disk change when the engine loads or unloads a model.

For an in-place round trip, add the matrix column count as a fourth field
to the scale test's input records. The test packs each plane in its own
allocation, checks the bytes against the loader, overwrites the unused
tail and expands backwards. It uses scratch space for 128 rows of scales
(eight bytes per column). The original allocation must be large enough
to hold the expanded plane.

### First loader measurements

We used the same conversation and 2,048-token prefill command as above.
The first comparison starts from the four-token unroll build. Its source
tree with tests is `586dbfabf05c7815b277d9008f4b435ca063c5a9`.
The packed engine uses `c9ad069cb6a628df7de893c38cb6b4d79eb78f6c`.
Both use the same benchmark binary. All matrices stay on the main GPU.

| Run | Layout | Engine ready, s | Tokens/s | Decode ms | Windows | Prefill ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Original | 42 | 58.0775 | 18458.1 | 404 | 1995 |
| 2 | Packed | 17 | 58.0574 | 18464.5 | 405 | 2003 |
| 3 | Packed | 17 | 58.0052 | 18481.1 | 404 | 2007 |
| 4 | Original | 16 | 57.9275 | 18505.9 | 404 | 2003 |

GPU weights fell from 15,465,397,824 to 15,103,843,904 bytes. The FFN cache
grew from 29 to 31 matrices, using 340 MiB of the 344.8 MiB saved. The KV
pool grew from 19,592 to 19,652 positions. The engine reported 2,329 MiB
free after loading, up from 2,325 MiB.

All 618 greedy tokens matched across eleven prompts. On the ten short
prompts (50 to 101 tokens), mean prefill rose from 144.4 to 231.7 ms.
MMQ needs an extra expansion pass over the weights. The 2,235-token
prompt used the FP16 path and took 2,068 ms versus 2,061 ms packed.
These are paired checks from one run per build. We did not repeat the
full KLD suite for this reversible layout.

For the reverse comparison we rebuilt the same engine source with
packing off. Tree `74009ab16ba2cab31979e03b913d4c06d8b69531` differs
from the packed build only in the CPU round-trip test.

| Run | Layout | Engine ready, s | Tokens/s | Decode ms | Windows | Prefill ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Packed | 17 | 58.1717 | 18428.2 | 405 | 2003 |
| 2 | Off | 46 | 57.9616 | 18495.0 | 404 | 2001 |
| 3 | Off | 17 | 57.8956 | 18516.1 | 404 | 2009 |
| 4 | Packed | 17 | 57.7263 | 18570.4 | 406 | 2009 |

Packing changed mean throughput by +0.05% in the first comparison and
+0.04% in the second. Both differences fall within run-to-run variation.
All runs stopped at 1,072 tokens. Packed runs accepted 666 to 668 drafts
versus 668 unpacked. Variation in speculative acceptance explains some
of the timing spread. The greedy checks above used separate prompts.

The two slow unpacked starts spent 39.6 and 43.7 seconds reading GPU
weights. File cache state was uncontrolled. The other unpacked starts
took 16 and 17 seconds. Packed starts took 17 seconds each. These
observations do not establish a cold-start advantage.

This version saved memory at the cost of slower short prompts. We tested
a direct reader next.

All 23 Turing tests passed on Linux. All 400 matrix scale planes matched
the loader and recovered their original bytes in place. On Windows the
repack, block and prompt targets built with CUDA 13.5 and the CPU test
passed. The local archive `build/format-lab/loader-trials.tar.xz` contains
the patches, commands, binary hashes, eight benchmark results, greedy
tokens, matrix counts and parity logs. Its SHA-256 is
`90a6b8812c8ea48d11e58afd060c412f5c1518d1b2da1377e40357557e6e7e76`.

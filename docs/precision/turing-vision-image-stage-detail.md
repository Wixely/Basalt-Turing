# Turing image-stage kernel breakdown

Analyzed 2026-12-12. Review 2026-12-19. Owner: agent.

The saved [photo stage trace](turing-vision-stage-map.md) covers 504 image
rows on the RTX 8000 at 250 W. Re-grouping its raw CUDA CSV by exact
kernel name resolves the 141.818 ms previously called "other kernels."
This is analysis of the existing CUPTI run, with its profiler overhead;
it is not a new speed measurement. The trace used the guarded FFN cache
and does not establish timings for every current service configuration.

| Image-row kernel group | Calls | GPU kernel time |
| --- | ---: | ---: |
| FP16 GEMM | 363 | 322.943 ms |
| NVFP4 weight conversion | 339 | 148.380 ms |
| Output rescaling | 363 | 32.319 ms |
| GDN recurrence | 48 | 31.925 ms |
| NVFP4 activation conversion | 363 | 15.559 ms |
| GDN paired projection | 48 | 15.447 ms |
| SwiGLU | 63 | 13.275 ms |

FP16 GEMM and weight conversion total 471.323 ms, or 74.6% of the
631.929 ms image-row GPU kernel sum. Recurrence and paired projection
together account for 47.372 ms. The existing output-rescaling operation
screen bounded its candidate at about 0.5 to 1 ms per image. Earlier
cuBLAS, conversion-grid, stream-overlap and larger-cache screens did not
justify a serving change. A larger product change needs an exact-output
operation check before a request-level benchmark. Owner: agent.
Broader quality and concurrent service checks remain open; owner: TBD.

## Image checkpoint keys

The server now uses the conversation store's 64-bit hash for the
image grid and all embedding bytes. The grid hash seeds the payload
hash. Existing image checkpoints keyed with FNV-1a will miss on first
use after an upgrade. Text keys and the storage format stay the same.

On the RTX 8000 host, a CPU probe hashed synthetic FP32 buffers with
5,120 columns. Each ABBA leg averaged 12 calls. Repeating the input
kept the key stable. Swapping the grid axes or changing the last byte
produced distinct keys.

| Image rows | FNV-1a | Conversation hash | Time saved per key |
| ---: | ---: | ---: | ---: |
| 475 | 7.752 ms | 0.673 ms | 7.079 ms |
| 494 | 8.061 ms | 0.700 ms | 7.361 ms |
| 999 | 16.338 ms | 1.422 ms | 14.916 ms |

These are isolated hash times. The [30-page comparison](turing-vision-475.md#installed-build-on-all-30-pages)
used the deployed FNV-1a binary. It excludes this change.

Six requests on a temporary Linux sm_75 build checked reuse. Page 03
reused zero tokens on first use and 498 on repeat. Substituting page
07 while keeping the page 03 question reset reuse to zero. The model
gave no answer to this mismatched question on either call, with 498
tokens reused on repeat. The actual page 07 question reused zero then
493 tokens. Both original questions returned the deployed answers
byte for byte. The temporary server and build were removed.

Private probe and response archive SHA-256
`94cd508950a5dc23070b5fa0e09d2a747acb40750954ac1cc34af3a7716c0696`.

## Warp-shared scale screen

A short operation probe on the real 17,408 x 5,120 FFN weight shape
computed each FP16 block scale once per eight CUDA lanes and broadcast
it within the warp. All 89,128,960 converted values matched the current
kernel bit for bit. In the last warmed ABBA block, baseline times were
527.074 and 522.754 us; shared-scale times were 572.450 and 572.568 us.
An earlier block drifted as clocks rose, so the stable block is the
useful comparison. Scale sharing was about 9% slower and was not retained.

The private probe source, baseline header hash, raw times and GPU sample
have archive SHA-256
`912c7145824dddb6daf40fe8a4986f47b01fb23825d3a453206d578eed3c90cd`.
The temporary executable and container were removed. Both installed
Sandstone APIs returned HTTP 200, and GPU use returned to 17,625 MiB.

## FP16 gate and up outputs

Measured 2026-12-12 on the RTX 8000 at 250 W. Two 17,408 x 5,120
products with 494 rows and a simplified SwiGLU took about 2.41 ms
with FP32 outputs and 2.27 ms with FP16 outputs in three warmed ABBA
blocks. Both used FP32 accumulation. The synthetic probe omitted the
production row exponents and tensor scales. Its small input range
missed a failure that affected every real request.

An isolated build stored the unscaled products as FP16. Both photos,
the document and a text control generated only exclamation marks.
Dividing the products by 4096 before storage and restoring that factor
inside SwiGLU recovered all three image answers. This suggests overflow.
The run did not count nonfinite intermediates.

The control and scaled builds used separate processes in that order,
one warm-up photo each, the same native pack, FP16 K/V, 4096 context,
one slot, no drafting, 512 image tokens and zero prompt reuse.

| Request | Control / scaled prompt ms | Control / scaled decode ms | Control / scaled HTTP ms |
| --- | ---: | ---: | ---: |
| Photo | 735.4 / 753.4 | 69.1 / 69.1 | 940.4 / 883.2 |
| Document | 755.5 / 748.1 | 310.7 / 310.4 | 1212.7 / 1203.8 |
| Text | 743.6 / 746.0 | 2174.0 / 2176.1 | 2954.8 / 2959.4 |

The remote command timed out after the scaled warm-up. The same
loaded process served the remaining requests after a gap. The photo
saved 75.2 ms outside the prompt and decode timers, so its lower wall
time cannot be credited to this kernel. Mean image prompt time rose
5.3 ms. Neither variant was retained.

The private archive includes source, binary hashes, requests, responses
and logs. SHA-256
`c0216df5dbc1a9659cec44b34b4fbb9b4d813663c57ba7a447eb72b07412a0b1`.
The photo trace attributes 3.695 ms to activation conversion before
126 gate and up products. The second call in each pair accounts for
1.873 ms. Sharing the conversion could save at most that much on this
trace. The larger gain came from the prompt cutoff below.

## 475-row prompt cutoff

Measured 2026-12-12. Review 2026-12-19. Owner: agent.

At the 512-token cap, eight of the 30 frozen DocVQA pages resize to
19 x 25 or 25 x 19 visual rows. Their prompts took 919 to 928 ms on
the [fused engine](turing-vision-fused-swiglu.md), even though larger
grids cleared the 480-row cutoff and took 728 to 771 ms. The guarded
Turing dense path now starts at 475 rows for both cached and uncached
products. The build option keeps its existing name and stays off by
default. The ordinary 1024-row threshold is unchanged.

Four fresh processes used the fused sources from `8b789d189` with
the 480-row option and FFN cache enabled. B changed the cutoff alone.
Both used the native Qwen3.8-27B NVFP4 pack on one RTX 8000 at 250 W,
FP16 K/V, 4096 context, one slot, no drafting, media-only checkpoints
and the deployed FP16 sidecar. Page 00 warmed each process. Pages
03, 07, 08, 10, 12, 19, 22 and 26 ran in order, then the 64-token
text control. All requests returned HTTP 200 with zero prompt reuse.

| Run | Mean document HTTP | Prompt | Generation | Text decode |
| --- | ---: | ---: | ---: | ---: |
| A1 | 1289.1 ms | 923.1 ms | 211.1 ms | 29.4 tok/s |
| B1 | 1110.9 ms | 729.1 ms | 236.9 ms | 29.4 tok/s |
| B2 | 1117.6 ms | 729.5 ms | 237.1 ms | 29.4 tok/s |
| A2 | 1282.2 ms | 923.4 ms | 211.1 ms | 29.4 tok/s |

Mean prompt time fell 21.0% and complete response time fell 13.3%
on these eight pages. Seven answers matched byte for byte. Both builds
missed page 10 under case-insensitive exact matching. B generated
17 tokens there against A's 11, accounting for the higher generation
mean. The text control matched exactly. This sample measures the
affected grid only. It gives no new comparison with llama.cpp.

The final shared cutoff produced the same binary as B. Engine SHA-256
values in A and B order were
`a221c5e40af156b7a6c1bb25a9536964ce021d5605bbe7aa0b89389c03a793b7`
and `e3d9b5552d91ad46868bb54c34f02c56d291c5811f32311f1ec8931840b2cb29`.
The private archive includes the source, config, commands, input hashes,
responses and run logs. Its SHA-256 is
`1e0e80cdceec739694dc309f02aebd7de65737dc6cdc64036f53d096547e685c`.
The [fixed-answer and llama.cpp checks](turing-vision-475.md) cover
the affected pages and text prompts around the cutoff.

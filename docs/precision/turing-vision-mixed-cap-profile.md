# Turing mixed-cap vision profile

Measured 2026-12-12. Review 2026-12-19. Owner: agent.

One RTX 8000 ran the native Qwen3.8-27B NVFP4 pack at 250 W, FP16 K/V,
4096 context, one request slot, no drafting and a resident vision
sidecar allocated for 1024 image tokens. The server used commit
`3c2c19f27`; the saved sidecar SHA-256 was
`ca63acf09b61bfb809439e1db92c59da3eb814f29d591d3035b194c669a5f6d5`.
One separate image warmed the process. Two document images then ran
512/1024/1024/512 and 1024/512/512/1024, respectively, with one
generated token per request. A distinct leading text tag prevented
prompt-prefix reuse; all eight requests returned HTTP 200 with zero
reused prompt tokens. Each cap's second request reused its sidecar
embedding; its first request encoded the image. The engine prompt timer
starts after encoding, while complete HTTP wall includes it.

| Mean of four requests per cap | 512 | 1024 | Increase |
| --- | ---: | ---: | ---: |
| Prompt tokens | 509 | 1,010 | 501 |
| Complete HTTP wall | 853.8 ms | 1,306.2 ms | 452.4 ms |
| Engine prompt work | 784.8 ms | 1,215.7 ms | 430.9 ms |
| Reported decode | 34.5 ms | 34.7 ms | 0.2 ms |
| Outside those timers | 34.5 ms | 55.8 ms | 21.3 ms |

The prompt-stage increase accounts for about 95% of the observed wall
increase. The two images' paired prompt increases were 427.8 and
433.9 ms. An initial run reused 1,014 and 490 prompt tokens on adjacent
same-cap requests; its timings are preserved in the archive and excluded
from this table. One output token checks the prompt path, not answer
quality or full-response speed.

The private evidence archive contains both raw request-timing sets, the
server log, configuration and source patch. Its SHA-256 is
`bb9b717943af198f6eef9c202659cb24f4519b09b43b28bb72fb7705e311eb24`.
The temporary container auto-removed, the active text API returned
HTTP 200, and free GPU memory returned to 27,746 MiB.

## Default-cap check

Measured 2026-12-12 at 250 W with server commit `ee1863ce5` and the
same sidecar. The model reserved 1024 image tokens and configured a
512-token default. One document returned HTTP 200 with 516 prompt
tokens when the request omitted `image_max_tokens`, 1,021 with an
explicit 1024, and 516 with an explicit 512. All three answers named
the same title. A request for 2048 returned HTTP 400 before encoding.
The first 512 response took 2.180 s and the repeated one 1.679 s;
this smoke check does not compare speed. The private evidence archive
SHA-256 is `92048de19dc628b13beed0e8187ddf08edae2efd4869070f146a5edcc613c2a5`.
The test container auto-removed, the active text API returned HTTP 200,
and free GPU memory returned to 27,746 MiB.

## Kernel growth at 1024 image tokens

Measured 2026-12-12 at 250 W. The server used `ee1863ce5`, the native
engine SHA-256 was `e45b3989574ef66389dd13bebd41f2cd64b3257fce22b819cc5b6714bd7e1baf`,
and the sidecar was the one named above. One separate image warmed the
process. The same document then ran at 512 and 1024 with distinct leading
text tags, one output token and no reused prompt tokens. Both returned
HTTP 200. CUPTI dropped no records.

| Stage or kernel group | 512 | 1024 | Increase |
| --- | ---: | ---: | ---: |
| Complete HTTP wall | 964.5 ms | 1,522.2 ms | 557.7 ms |
| Reported engine prompt | 796.4 ms | 1,233.9 ms | 437.5 ms |
| Main-model GPU kernel sum | 823.0 ms | 1,259.2 ms | 436.2 ms |
| Main-model FP16 GEMM | 321.0 ms | 596.9 ms | 275.8 ms |
| Main-model weight conversion | 138.8 ms | 139.7 ms | 0.9 ms |
| Vision-sidecar GPU kernel sum | 53.9 ms | 136.1 ms | 82.2 ms |
| Vision-sidecar attention | 15.0 ms | 57.2 ms | 42.3 ms |
| Reported decode | 34.9 ms | 35.2 ms | 0.3 ms |

The main-model FP16 GEMM accounts for the largest measured kernel increase.
It ran 363 times at each cap; its summed duration rose with the longer
image prefix. Sidecar attention also grew, while weight conversion stayed
nearly flat. CUPTI records were grouped by client request timestamps.
Their kernel sums include decode, may overlap, and carry profiler overhead,
so this capture identifies work to investigate rather than a speed gain.
The private archive contains request timings, raw traces, the analysis,
configuration and patches; its SHA-256 is
`ff9c990fc1781d8890ed24d1fbec518ce15c67085749aafb0f327d8c98e5d34d`.
The temporary container and source copy were removed. The active text API
returned HTTP 200 and free GPU memory returned to 27,746 MiB.

The [999-row algorithm screen](turing-vision-fp16-screens.md#999-row-ffn-algorithm-check)
found no useful cuBLAS or cuBLASLt substitution for the dominant FFN
products. A [larger attention query tile](turing-vision-attention.md)
reduced direct sidecar encode time with identical embeddings; its HTTP
wall result was inconclusive. Next action, owner agent: assess weight
conversion for a larger measured gain.
Keep 512 as the fast default and 1024 as a request choice while broader
document-quality evidence remains limited. Owner TBD: Windows and
Blackwell runtime checks.

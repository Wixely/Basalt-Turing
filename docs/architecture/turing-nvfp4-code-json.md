# Same-weight MTP on code, JSON and short text

Measured 2026-12-13. Review 2026-12-20. Owner agent.

Sandstone decoded **62.80 tokens/s** and llama.cpp **39.25 tokens/s**
with the same NVFP4 weights and MTP enabled. That is **60.0% higher
throughput** or **37.5% less decode time** for this eight-request mix.
Each engine decoded 1,008 timed tokens across two fresh processes.
Sandstone took 16.051 seconds and llama.cpp took 25.678 seconds.

| Tokens/s in process order | llama.cpp A1 | Sandstone B1 | Sandstone B2 | llama.cpp A2 | Gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured | 47.62 | 76.35 | 76.18 | 47.43 | +60.5% |
| Conversation | 32.63 | 54.17 | 54.13 | 32.53 | +66.2% |
| Code | 38.57 | 60.78 | 60.73 | 38.51 | +57.6% |
| Mixed JSON | 41.33 | 63.89 | 63.86 | 41.25 | +54.7% |
| Combined | 39.31 | 62.83 | 62.77 | 39.20 | +60.0% |

Both engines repeated their own outputs exactly. Seven of the eight
requests matched across engines for all 64 generated tokens. As in the
[previous comparison](turing-nvfp4-comparison.md), the first conversation
diverged at token 22. Restricting the comparison to matching answers
gives 64.27 versus 40.37 tokens/s, a **59.2%** lead.

The original four requests alone reached **63.33 versus 38.66 tokens/s**
(+63.8%). The earlier runs measured 59.00 versus 38.74 (+52.3%).
Sandstone's rate rose about 7.3% between sessions. That historical
difference includes the intervening engine changes and any system drift.

## Code and mixed JSON

| Request | Input tokens | Sandstone tokens/s | llama.cpp tokens/s | Gain |
| --- | ---: | ---: | ---: | ---: |
| C# merge | 40 | 69.39 | 44.07 | +57.5% |
| SQL ranking | 65 | 54.03 | 34.25 | +57.8% |
| Library JSON | 53 | 62.06 | 38.86 | +59.7% |
| Inventory JSON | 53 | 65.80 | 44.04 | +49.4% |

All four prefixes matched token for token. The C# sample stopped in
the XML documentation comments. SQL stopped inside an expression and
both JSON responses ended before the document was complete. This
measures short generation speed. It cannot establish that the generated
code runs or that a complete JSON document would parse.

## What ran

Sandstone `914122319` and llama.cpp build 12977 (`1579b0254`) ran
Qwen3.8-27B on the same Quadro RTX 8000 48 GB at 250 W. We reused
the [QUASAR NVFP4 pack and conversion checks](turing-nvfp4-comparison.md).
The repacker verified 400 NVFP4 tensors and 867 unchanged payloads.
The GGUF SHA-256 matched the earlier comparison. Both engines used GPU
dense layers, no expert tiers and FP16 KV. Sandstone held 2.37 GiB of
embeddings in pinned host memory. The idle text API stayed resident
and the vision model stayed unloaded.

| Setting | Sandstone | llama.cpp |
| --- | --- | --- |
| Input | Native `BGEN` | Loopback `/completion` |
| MTP | `--spec 4` (anchor plus up to three drafts) | `--spec-type draft-mtp --spec-draft-n-max 3` |
| Context and slots | `--max-context 4096 --max-running 1` | `--ctx-size 4096 --parallel 1` |
| Cache | `--kv fp16 --prompt-cache 0` | `--cache-type-k f16 --cache-type-v f16`, `cache_prompt=false` |
| Other | Linux Release, sm_75, qwen35, 475-row path and FFN cache off | `--gpu-layers 99 --flash-attn on --threads 8 --no-webui --metrics` |

Each process served a structured warm-up, then the original structured
and conversation pairs, then four new requests. The code prompts asked
for a C# sorted-array merge and a PostgreSQL revenue ranking. The JSON
prompts asked for library records with plot summaries and warehouse
inventory with inspection notes. These test free-text fields inside
structured output. We used no grammar constraint.

The clients supplied the same token IDs, including leading ID 42 for
warm-up and 43 then 44 for each measured pair. Structured and
conversation requests repeat a prompt with different leading IDs.
The other pairs have different prompts. Temperature was zero, seed 42
and the generation limit 64 tokens with normal EOS handling.

We count 63 intervals after the first token per request. Rates divide
the total timed tokens by total native `BDONE` or llama.cpp
`predicted_ms` seconds. Loading, prompt processing, first-token latency
and client transport are excluded. The first llama.cpp warm-up took
37.7 seconds for prompt processing and 10.0 seconds for decode.
The second process reused its CUDA compilation cache.

Both engines reported active drafts, 64 generated tokens and zero
prompt reuse on every timed request. The peak sampled GPU temperature
was 47.56 °C. No sample showed software thermal slowdown.

## Did earlier draft recovery help these prompts?

We separately compared Sandstone before and after the
[four-window recovery rule](turing-draft-recovery.md). Both used the
same settings above. Each fresh process ran one structured warm-up and
the four new code and JSON prompts. The change cost 26.2 ms across
eight timed requests per build, with identical output IDs.

| Tokens/s | Previous A1 | Current B1 | Current B2 | Previous A2 | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 61.02 | 60.72 | 60.62 | 61.05 | −0.60% |
| Mixed JSON | 63.94 | 63.97 | 63.88 | 63.94 | −0.03% |
| Combined | 62.45 | 62.30 | 62.20 | 62.46 | −0.32% |

SQL accounted for 25.6 ms of the difference. The new rule accepted
39 of 54 offered drafts on SQL, up from 37 of 52. Both builds still
needed 27 verification windows. The [complete answers](turing-complete-outputs.md)
show how retry costs changed as the model finished each task.

## Evidence

The previous build used the runtime sources from `366a3f1ba`, obtained
by reverting only the recovery patch in the isolated build tree.
The [model hashes](turing-nvfp4-comparison.md#evidence-and-follow-up)
and llama.cpp image are unchanged. The private archive includes the
conversion check, launch scripts, clients, prompts, timings, token
IDs and GPU samples. The temporary GGUF was removed after testing.

- Current executable SHA-256 `ff6bdfcff43b7a412a841e38e86246e563a6e42029e8a5a2f37fb0170cc0a6bc`
- Previous executable SHA-256 `8c780b24607a575470c1bd8e984f91387fdd0a69b3ba6821ddca96de24600d7e`
- Archive SHA-256 `d0413a26696e0143498fb3c1b10b469f57b92614c746575de64ec28e90d5b493`

# Scale conversion, compression, context and speculative decoding

## Faster scale conversion in packed MMQ

On the Quadro RTX 8000 at 250 W, we tested seven variations on the
packed reader against the original. Each ran twice across seven matrix
shapes and 23 prompt lengths. Moving the E4M3 bits into a half and
multiplying the converted float by 128 saved 2.16% on the weighted
kernel timings. This corrects the exponent bias exactly, including for
subnormals. The reader still maps code 127 to zero. The change only
affects Turing's packed MMQ path.

We ran Qwen3.8 27B with FP16 KV, `--spec 4`, one slot, a 4,096-token
context and no prompt reuse. We ran the three builds in table order,
then in reverse. Each run produced the same 986 greedy tokens across
34 prompts. The table covers the 23 prompts of 74 to 475 tokens. The
last column includes prompt processing and 16 output tokens.

| Weights | Mean prefill, ms | Mean completion, ms |
| --- | ---: | ---: |
| Ordinary NVFP4 | 406.02 | 731.09 |
| Packed, previous conversion | 409.02 | 730.39 |
| Packed, half conversion | 401.07 | 721.81 |

The half conversion cut prefill time by 1.95% against the previous
packed reader and 1.22% against ordinary NVFP4. The packed builds
cached 31 feed-forward matrices and the ordinary build cached 29.
The comparison between packed builds isolates the conversion change.

In a separate ABBA run of `conv -p 2048`, the packed baseline delivered
58.63 and 58.68 tokens/s and the new build delivered 58.66 and 58.79.
All four runs took 404 windows for 1,072 tokens. The number of drafts
offered varied from 1,080 to 1,083. Treat decode speed as unchanged.
One candidate load took 45.7 seconds to read the GPU weights against
13.4 to 13.5 seconds for the other three. The delay occurred before
timing started. We did not establish its cause.

### Compressing the four-bit codes

The 400 matrices contain 11,600 MiB of codes before the separate
scales. We read the original model and tested 64 KiB blocks on the CPU.
Each decoder reproduced every byte, including both encodings of zero.
The sizes below include four bytes per block for the length and mode.
Each block can fall back to raw storage.

| Encoding | MiB saved |
| --- | ---: |
| Zstandard level 1 on packed bytes | 3.11 |
| Zstandard on one byte per four-bit value | 234.49 |
| Zstandard on bit planes | ?0.71 |
| Best Zstandard layout per block | 234.99 |
| Range asymmetric numeral systems (rANS) | 357.09 |

The rANS prototype used a 4,096-count distribution per matrix. We
counted 32 bytes per frequency table and four bytes per compressed
block for decoder state. The measured symbol frequencies imply a
359.46 MiB saving for an ideal independent-symbol coder before metadata.
The prototype therefore captured most of the savings available to
that model. A deployable file would also need an index for random access.

These are encoded sizes. The engine still needs the original codes
in VRAM. A GPU decoder would need a separate speed test, especially
for the small, scattered reads during generation.

### Spending the savings on context

We held the starting free memory at 24,352 MiB and set
`--vram-reserve-mib 4800` on both builds to create a repeatable limit.
The context sizes left too little headroom for the optional feed-forward
cache. At 68 KiB per position the KV pool grew from 21,520 to 26,700
positions. These figures include space needed for session buffers, so
neither is a usable prompt limit.

| Context limit | Input tokens | Ordinary NVFP4 | Packed, half conversion |
| ---: | ---: | ---: | ---: |
| 14,336 | 14,000 | 13.59 s | 13.65 s |
| 19,456 | 19,000 | Refused at startup | 18.83 s |

The larger context required 1,656 MiB against 1,429 MiB available
with ordinary weights. Each successful request returned the same ten
token IDs and correctly identified the dispatch reference near the
beginning of a synthetic ledger. We ran each case once. This checks
retrieval under a constrained budget. It does not establish a maximum
context or general long-context answer quality.

### Speculative decoding

With the new packed reader we ran the 11 natural-language and coding
prompts at `--spec` values 4, 3, 2, 2, 3 and 4. Every run matched all
618 greedy tokens and stop reasons from the first packed candidate
run. These are averages of two runs, summed over 11 requests.

| Window | Verification windows | Decode, s | Total, s |
| ---: | ---: | ---: | ---: |
| 4 | 236 | 10.085 | 14.058 |
| 3 | 262 | 10.739 | 14.711 |
| 2 | 344 | 12.939 | 16.909 |

Keep `--spec 4` for this workload. It cut total time by 4.4% versus
3 and 16.9% versus 2. Most of the advantage over 3 came from JSON,
Python and email. The two-token setting accepted 264 of 333 drafts,
a higher proportion than 372 of 535 or 536 at four, but took 108
extra windows. First-token times differed by less than 4 ms summed
over the 11 prompts.

### Verification

The source trees for these runs were
`31db2af059d7ff8263372578b2edeb17520a04f8` for both baselines and
`bb9d9c565e095647b92b6a680bee2461ff11cc00` for the candidate.
The packed builds enabled `SANDSTONE_TURING_PACK_SCALES`. The only
source difference was the conversion in `compact_mmq.cuh`.
All 23 Linux Turing tests passed. On Windows we built the repack,
block and prompt targets for SM75 and ran the CPU repack test.
We did not repeat the full distributional quality suite or run on
Blackwell for this Turing-only change.

The local archive `build/format-lab/quad-trials.tar.xz` contains the
reader patch, binary hashes, test logs, timings, token comparisons
and CPU codec experiments. Its SHA-256 is
`dfc67a55b8461a797d97ee457ae0ed66ed050b5dd3bc77cb22bafba1491fe571`.

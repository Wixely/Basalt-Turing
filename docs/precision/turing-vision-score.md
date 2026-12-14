# Teacher-forced vision scoring

Implemented and checked 2026-12-12. Review 2026-12-19. Owner: agent.

`GENI score=N` now reads image embeddings in the prompt and writes
teacher-forced answer rows through the existing quality scorer. Media
tokens in the scored continuation are rejected. The `ppl=K` base gate
remains text only. This change uses the shared request path and does not
alter normal inference or the installed vision service.

One DocVQA image tested the path at a 512-token image cap. The image
encoder produced 494 visual tokens. The tokenized prompt had 525 tokens;
the fixed answer `LSE` had two tokens. Scoring from position 524 wrote
rows 524 and 525, targeting token IDs 43 and 896 with log probabilities
of -0.023024 and -0.000103. The request completed with `DONE 2`.
This verifies the request plumbing and row positions. It does not
compare precisions or establish image quality.

The tested sm_75 engine SHA-256 was
`f88ada0cc8ec06155d57ca04fade0e0beeb4ab881e9048ce97b935f2680b5987`.
The FP16 image encoder SHA-256 was
`ca63acf09b61bfb809439e1db92c59da3eb814f29d591d3035b194c669a5f6d5`.
The private evidence archive SHA-256 is
`d4a8f099972a95fb251667ccc9f200399db7780419b84aa05234ff56932535c1`.
It retains the image, input hashes, token stream, row output, protocol,
build log and candidate source. The temporary container auto-removed,
GPU use returned to 17,625 MiB and both installed APIs remained healthy.

## Ten-document paired precision screen

Measured 2026-12-12 at 250 W. The fixed DocVQA rows were 0, 3, 6, 9,
12, 15, 18, 21, 24 and 27 from the earlier 30-page selection. Both
sidecars encoded the same ten verified image files at a 1024-token cap.
Their image-token shapes matched, and the tokenized prompt lengths
matched the earlier API requests. Each build scored the same fixed
answer tokens with the same model and engine, no drafting and no prompt
cache. The ten answers matched the published answers on this selection.

| Teacher-forced answer rows | BF16 reference against FP16 |
| --- | ---: |
| Same top choice | 53/53 |
| Mean coarse KL | 0.001109 nats |
| Case-bootstrap 95% interval | 0.000486 to 0.002216 nats |
| Largest row KL | 0.014482 nats |
| Lowest shared top-256 mass | 99.33% |
| FP16/BF16 perplexity on fixed targets | 0.98349 |
| Case-bootstrap 95% interval for perplexity ratio | 0.94414 to 1.00361 |

The KL calculation groups tokens missing from either top-256 list into
one residual bucket and normalizes rounded probabilities. This is a
ten-document screen; it does not cover the inherited full quality suite
or measure the bias from the truncated tail. The separate processes ran
in FP16 then BF16 order, so their times are not a paired speed result.

The BF16 sidecar SHA-256 was
`815ef302945d28fe52b7108c1d222765fc2ee791b9331abcfe187e9cfee18ee6`.
The private evidence archive SHA-256 is
`0b9834ee5a40a1129615e2af08e9517181d1fa47aaac44c0db5e701925f9ba8e`.
It retains the ten images, token streams, embedding hashes, raw score
rows, case boundaries, build hashes, analysis and logs. The test
containers auto-removed, GPU use returned to 17,625 MiB and both
installed APIs stayed healthy.

## MMStar full-vocabulary screen

Measured 2026-12-12 at 250 W. The frozen MMStar selection has five
questions from each of six categories. The pinned dataset and all 30
preprocessed image hashes matched the earlier run. Both sidecars had
the same image-token shapes. Each engine scored the published option
letter after the same image prompt with no drafting or prompt cache.
The scorer's 20/30 published-letter top choices reproduced the saved
greedy run's exact ten misses.

| Full-vocabulary answer rows | BF16 reference against FP16 |
| --- | ---: |
| Same top choice | 30/30 |
| Mean KL | 0.001659 nats |
| Case-bootstrap 95% interval | 0.000925 to 0.002508 nats |
| Largest row KL | 0.007665 nats |
| FP16/BF16 perplexity on published letters | 1.00182 |
| Case-bootstrap 95% interval for perplexity ratio | 0.98043 to 1.02601 |
| Mean loss from a shared top-256 bucket | 0.00000016 nats |

The top-256 lists shared at least 99.983% of each row's probability
mass. The full-vocabulary calculation removes that truncation from the
headline KL. Each image supplies one scored answer token, so this is
a varied image screen rather than the inherited text quality corpus.
The two engines ran in separate processes; their wall times are not a
paired speed result.

The private evidence archive SHA-256 is
`d76b6fec88890329ef4f18b9612b0a345de096b8b3df1d1ada5600ff42dfce23`.
It retains the 30 images, exact tokens, embedding hashes, full score
rows, case boundaries, scorer, analysis and logs. Temporary datasets,
embeddings and containers were removed after verification. Both APIs
stayed healthy and GPU use returned to 17,625 MiB.

The [sm_75 build decision](turing-vision-default.md) uses this screen
with the earlier document and speed checks. Next action, owner agent:
profile the remaining warmed image path. Owner TBD: Windows and
Blackwell runtime checks.

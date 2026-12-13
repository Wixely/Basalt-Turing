# Final fused vision MMStar check

Measured 2026-12-12. Review 2026-12-19. Owner: agent.

The deployed fused engine and guarded FP16 image encoder answered the
frozen 30-question MMStar sample at a 1024-token image cap. The pinned
dataset, selection, manifest and all 30 preprocessed image hashes matched
the earlier resident run. Requests used temperature zero, seed 42, no
reasoning, a 16-token answer limit and no prompt cache. All returned HTTP
200.

| Check | Earlier FP16 run | Final fused API |
| --- | ---: | ---: |
| Exact option-letter matches | 20/30 | 20/30 |
| Answers identical to earlier run | 30/30 | 30/30 |

The first request took 21.245 s including model loading. The other 29
requests averaged 0.612 s complete HTTP wall time; these figures are not
a paired speed comparison with the resident run or llama.cpp. Prompt
lengths ranged from 120 to 860 tokens. The model was served beside the
installed text API. The vision service remained available and unloads
after its idle interval.

The engine and encoder SHA-256 values were
`0d6f638876eb6eaa882bf73673eb419f9708f8db0cd98763ce01dd58c6b81739`
and `ca63acf09b61bfb809439e1db92c59da3eb814f29d591d3035b194c669a5f6d5`.
The private evidence archive SHA-256 is
`46876574b18d7c6807b115af2b2252463f74710ea5fc6c878225395336ddd659`.
It retains the frozen manifest, image and request hashes, preprocessing
source, request driver, earlier and final responses, timings and score.
The dataset and generated images were removed after verification.

This check completes the plan's frozen MMStar rerun. The selected
[high-resolution document slice](turing-vision-fusion-quality.md#high-resolution-document-check)
is also complete on the final fused build. The later
[full-vocabulary MMStar screen](turing-vision-score.md#mmstar-full-vocabulary-screen)
supplies paired answer distributions for the
[sm_75 build decision](turing-vision-default.md). Next action, owner agent:
profile the remaining warmed image path. Owner TBD:
concurrent requests, Windows and Blackwell runtime checks.

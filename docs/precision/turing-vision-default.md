# RTX 8000 vision FP16 build default

Measured 2026-12-12. Review 2026-12-19. Owner: agent.

A clean sm_75 vision build now selects FP16 encoder matrices. A clean
sm_120 configuration still selects BF16, and an existing CMake cache keeps its
explicit value. The installed vision service already runs FP16, so this
changes future builds rather than its current service state. BF16 can
still be built with `-DSANDSTONE_TURING_VISION_FP16=OFF` for comparison.

| RTX 8000 evidence at 250 W | Result |
| --- | ---: |
| Paired complete HTTP wall, two images | FP16 1.127 s; BF16 1.307 s |
| Frozen MMStar published-answer matches | 20/30 in both builds |
| MMStar full-vocabulary top choice agreement | 30/30 |
| MMStar mean BF16-to-FP16 KL | 0.001659 nats |
| MMStar FP16/BF16 perplexity on published letters | 1.00182; 95% case interval 0.98043 to 1.02601 |
| Ten DocVQA teacher-forced top choices | 53/53 |
| Ten DocVQA FP16/BF16 perplexity on fixed answers | 0.98349; 95% case interval 0.94414 to 1.00361 |

The paired request test found 13.8% less wall time with FP16. The
[MMStar full-vocabulary screen](turing-vision-score.md#mmstar-full-vocabulary-screen)
also reproduced the same ten incorrect top choices as the saved greedy
run. Its top-256 truncation changed mean KL by 0.00000016 nats. The
[document screen](turing-vision-score.md#ten-document-paired-precision-screen)
covered answer rows from ten fixed pages. The separate scoring runs
make no new speed claim.

FP16 changes numeric output. The inherited text quality corpus cannot
exercise the image encoder, so the vision-specific screens above inform
this default. They do not prove equivalence for every image or model.
Only Qwen3.8-27B on the RTX 8000 has been measured. Windows and
Blackwell runtime behavior remain untested.

Fresh sm_75 and sm_120 CMake configurations selected ON and OFF,
respectively. The sm_75 target built, and its embedding for one
1024-token document matched the deployed FP16 sidecar byte for byte.
The new binary and deployed sidecar SHA-256 values were
`69b9faf0ff2335179be532c9562f4e65b01091d3dfa4de95face85e128404fbc`
and `ca63acf09b61bfb809439e1db92c59da3eb814f29d591d3035b194c669a5f6d5`.
The private build evidence archive SHA-256 is
`980ba386cd9914a9117a9ba2b6459c27687f7fdd4d2da7c698b8a2d272c73595`.
Temporary containers auto-removed, GPU use returned to 17,625 MiB,
and both installed APIs remained healthy.

Next action, owner agent: profile the remaining warmed image path with
short fixed requests before selecting another kernel change. Owner TBD:
concurrent requests, Windows and Blackwell runtime checks, and concurrent GPU use.

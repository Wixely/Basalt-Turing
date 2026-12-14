# RTX 8000 vision opt-in

Engine deployed 2026-12-12. HTTP handler updated 2026-12-13.
Review 2026-12-20. Owner is the deployment agent.

A separate loopback vision API is enabled on the RTX 8000 host at
`127.0.0.1:18104`. Its systemd unit is `sandstone-vision-api.service`.
It uses the cutoff from `96e582365` and the guarded FP16 image
encoder. The existing text API remains at port 18084.

The vision service starts unloaded. The first request loads the encoder
and model; after 60 seconds idle, it releases their GPU allocation.
Loading requires at least 24,000 MiB free, so a busy GPU can cause a
503 instead. It uses one request slot, context 4096, FP16 K/V, no
drafting and media-only image checkpoints. The encoder allocates for
1024 image tokens, but defaults each request to 512. A document request
can set top-level `image_max_tokens` to `1024`.

## Large image uploads

The vision service runs the HTTP handler from `3882a050b`. We replaced
only `serve/handler.py` in the vision runtime and restarted its systemd unit.
The first probe sent an empty JSON object and timed out after the interim
reply, triggering rollback. On retry a malformed JSON body elicited
`100 Continue` and then `400 Bad Request` without loading the model.
The [eight-page comparison](turing-current-comparison.md#deployed-vision-service)
checks actual image uploads.

The installed handler SHA-256 is
`260e7607eb6d5a854a18ee93288aa033448280c46dbc82750e4a24b8760681ac`.
For rollback, check the saved `handler.before` against SHA-256
`8ce1df4d4accda2823b91713c429c4ab3ded251ed935d7a6aa5f89bc3cda61b8`.
When the vision service is idle, restore that file as `serve/handler.py`
in the vision runtime, restart `sandstone-vision-api.service` and check
that `/health` reports images enabled and the model unloaded.

## Checked behavior

The original checks below predate the [loader change](turing-model-reload.md).
The [Q8 and loader update](#q8-and-loader-update) covers the current binaries.

The mixed-cap check used the same DocVQA image and question at 512,
1024, then 512 tokens in one loaded process. All three requests returned
HTTP 200 and zero cached prompt tokens.

| Request cap | Answer | Prompt tokens | HTTP wall |
| --- | --- | ---: | ---: |
| 512, first cold request | Simon & Spitali | 525 | 20.940 s |
| 1024 | Simon & Spitalli | 1,003 | 1.566 s |
| 512, repeated image | Simon & Spitali | 525 | 0.964 s |

The published answer is “Simon & Spitalli.” The first wall time includes
model loading, and the final request reused an encoded image, so these
three times are a function check. The [ten-page check](../precision/turing-vision-fusion-quality.md#high-resolution-document-check)
found 9/10 correct at 1024 tokens against 5/10 at 512 on a selected
difficult slice. The [paired precision check](../precision/turing-vision-fusion-quality.md#short-paired-precision-check)
found a 13.8% complete-wall reduction from FP16 over BF16 on two images.

Before a request, `/health` reported `images: true`, `loaded: false`
and the GPU used 17,625 MiB beside the installed text API. Active use
was 40,243 MiB at a 250 W limit. After the test's 12-second idle
interval, it returned to 17,625 MiB. The deployed service answered
an inline 1024-token JPEG request with the same correct answer, then
returned to 17,625 MiB after its 60-second idle interval. It remains
enabled and active with `loaded: false` at rest. The installed text API
stayed healthy. Only the two intended Sandstone containers remain.

Cold image requests took 20 to 21 seconds in the final checks. Two
earlier trials took 55 and 61 seconds while model loading was slower.
Cold startup is variable and separate from the warmed vision speed
comparison. The service uses the cached container image and a 51 MiB
engine binary; temporary test containers auto-removed.

The original deployment used engine SHA-256
`0d6f638876eb6eaa882bf73673eb419f9708f8db0cd98763ce01dd58c6b81739`.
The image sidecar SHA-256 is
`ca63acf09b61bfb809439e1db92c59da3eb814f29d591d3035b194c669a5f6d5`.
The private evidence archive SHA-256 is
`f6c8a46ae617b9e1f2216575d4d9d9c8bd4f464a4c7d5b0d743df6494dfdf4d3`.
It retains the unit, configuration, source changes, binary, exact request
and image, responses, health states, tests, logs, GPU samples and hashes.
Twenty-seven focused server and cache checks passed. The lazy sidecar
startup, idle-time and failed-load cleanup fixes are commits `23cf1c35e`,
`4983681fd` and `a654bb6f3`. The failed-load cleanup was checked with
a simulated engine failure; GPU failure injection was not run.

The [final MMStar check](../precision/turing-vision-final-mmstar.md)
matched all 30 earlier FP16 answers. A
[ten-document distribution screen](../precision/turing-vision-fp16.md#ten-document-paired-distribution-screen)
kept all 53 top choices. The [sm_75 build default](../precision/turing-vision-default.md)
now selects FP16. The installed service already used it.

## 475-row update

On 2026-12-12 the opt-in service switched to the
[475-row build](../precision/turing-vision-475.md) with image scoring.
That engine had SHA-256
`359b120ae648a12ef3841a0d4a2d6f403da55f203d33459435f56c5cd96e5553`.
The original engine remains alongside it with suffix `.pre475`.
To roll back, check that the vision service is idle, verify the saved
file against the original hash above, copy it to a temporary sibling
and atomically replace the active file. Restart only the opt-in vision
unit. Check the mounted hash, image response and idle GPU release.

## Q8 and loader update

On 2026-12-12 we deployed the [tested text binary](turing-q8-comparison.md)
and a separate vision build. Both use the aligned Q8 reads and the updated
loader. The text service kept `--spec 3` (two drafts). The matched
benchmark used `--spec 4`. Docker initially returned HTTP 409 while
removing the previous container. The rollback restored the prior build.
The retry waited for removal, then verified the new process hash, unchanged
container settings and identical greedy answers for raw, streaming and
chat requests.

The vision build used the [README configuration](../../README.md#build-and-settings)
at `4d10fb148` with one local adjustment. In `src/dense/model.cpp`, set
both FFN `cache_limit` constants to 4 GiB (`size_t(4) << 30` and
`4ull << 30`) before building. This retains the previous memory budget.
The [larger cache](../precision/turing-vision-ffn-cache.md#larger-admission-aware-cache)
used another 3,060 MiB to save 8–9 ms per answer on two documents.
The FP16 encoder and lazy service settings stayed unchanged.

| DocVQA page | Temporary API, local file | Live API, inline image | Live prompt |
| --- | ---: | ---: | ---: |
| 03, first request including load | 30.113 s | 10.092 s | 769.9 ms |
| 07, warm | 1.178 s | 1.177 s | 724.6 ms |

Both processes repeated the two earlier answers with zero prompt reuse.
The large first-request spread includes uncontrolled file cache effects.
These checks do not replace the earlier 30-page comparison.
Free GPU memory fell from 27,744 to 5,128 MiB with vision loaded and
returned to 27,744 MiB after the 60-second idle unload. Text stayed
loaded. The private deployment evidence has SHA-256
`74ff1c015ce3879a421adfa6ac22f2c4e7f6096674ba436febb0069a9a706186`.

The vision engine SHA-256 is
`6e233f8c3d6b8cb402e5bc8fc123e76aed9e14590e51d2c972f52159e7c4149b`.
Both services retain the previous engine as a sibling with suffix
`.pre-q8-1212`. For vision, use the 475-row hash above to check that
copy before following the rollback steps.

Owner TBD:
concurrent vision requests, Windows and Blackwell runtime checks,
and sharing a GPU with other active services.

# Turing image sidecar timing bound

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

The guarded FP16 sidecar reported 108 ms to encode DocVQA image 00 and
94 ms for image 14. These were consecutive `ENC` calls in one resident
sidecar process at the RTX 8000's 250 W limit. The earlier 512-token API
run used the same saved JPEGs, guarded sidecar binary and model pack.
It served the documents in its 30-item order, with zero prompt reuse.

| Document | Complete HTTP wall | Engine prompt | Engine generation | Wall less engine | Direct sidecar | Remainder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 00 | 1,019.287 ms | 765.0 ms | 104.4 ms | 149.887 ms | 108 ms | 41.887 ms |
| 14 | 1,255.988 ms | 788.0 ms | 349.4 ms | 118.588 ms | 94 ms | 24.588 ms |

The sidecar and API requests ran in separate processes, and the engine
and HTTP timers have different boundaries. The last column estimates
the remaining media preparation, file handling, scheduling and response
work; it is not an exact stage measurement. The larger image-prefill
stage remains the stronger target for a substantial request speedup.

The direct sidecar process exited, its two temporary embedding files
were removed, and the installed text API returned HTTP 200. The private
request, response, configuration, sidecar output and hash archive has
SHA-256
`96f6c4e7ad35242fa7ca4087da046018f6e16666b8a9362b40844d6eddc4e68d`.

Next action, owner agent: weigh the measured retained-weight cache gain
against shared-host VRAM headroom before a longer API quality run. Keep
the 512-token image cap and guarded FP16 sidecar.

# Turing vision request-order screen

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

The image-stage trace spends about 74 ms reading text before a photo.
Putting the same image before the same question was checked as a possible
way to reduce that work without changing the engine. A single loaded
on-demand process served an excluded document warm-up, then three saved
TextVQA photos in text-first, image-first, image-first, text-first order.
Only the two user content parts changed order. All twelve timed requests
returned HTTP 200 with the same prompt-token counts and zero reused
tokens. The RTX 8000 power limit was 250 W.

| Mean of three photos | Text-first A1 | Image-first B1 | Image-first B2 | Text-first A2 |
| --- | ---: | ---: | ---: | ---: |
| Complete HTTP wall | 0.953 s | 0.879 s | 0.880 s | 0.869 s |
| Reported prompt work | 751.5 ms | 749.5 ms | 750.7 ms | 751.9 ms |

The apparent HTTP gain follows an 84 ms fall between the two text-first
legs. Reported engine prompt work is nearly unchanged, so this check
does not support a request-order speed gain. The warm-up took 36.6 s,
and the server reported 41.9 s to load weights; those unusually slow
first-use spans are excluded from the table and remain unexplained.

Image-first changed `Dakota Digital` and `Jim Beam` to lowercase answers;
the camera answer also used one more output token. The third answer
matched. The simple case-insensitive score on these three questions
would be unchanged, but their output sequences are not identical.
The normal request order and service configuration remain unchanged.

The private 24-entry archive retains both request variants, all
responses, timing order, server log, commands and input hashes. Its
SHA-256 is `f1b6f3d9804fac9c5b545c79960a8866237a288a2d65a046c5f403438ded20e6`.
The temporary container exited, the installed text API returned HTTP
200 and free GPU memory returned to 27,746 MiB. Next action, owner
agent: improve the model's measured image-row computation while keeping
the 512-token image budget and original prompt content order.

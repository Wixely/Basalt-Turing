# Turing vision checkpoint concurrency screen

Measured 2026-12-11. Review 2026-12-18. Owner: agent.

The off-by-default image checkpoint option was checked with two simultaneous
requests on the RTX 8000. Both temporary servers used two running slots,
4,096 context, the same native pack and guarded FP16 image encoder, and a
250 W power limit. The candidate engine SHA-256 was
`871d4d42f1fa7a034de2ac2f98f26ee5a7adee96b6353c1dc5b1b9b558447eda`;
the encoder SHA-256 was
`7ac047f087f5d8309d2409feba6723ad9139f05130a7f1814f2889b53fc3a805`.
Each process warmed up before a TextVQA photo and DocVQA document were
submitted concurrently. Logs show both slots active during each pair.

| Run | Document slot | Photo answer | Document answer |
| --- | ---: | --- | --- |
| Option off, simultaneous start | 1 | `Dakota Digital` | `Cigars - Pipes - Lighters - Smokers Accessories` |
| Option on, simultaneous start | 2 | `Dakota Digital` | `Cigars, Pipes, Lighters, Smokers Accessories` |
| Option off, photo sent 100 ms earlier | 1 | `Dakota Digital` | `Cigars - Pipes - Lighters - Smokers Accessories` |
| Option on, photo sent 100 ms earlier | 1 | `Dakota Digital` | `Cigars - Pipes - Lighters - Smokers Accessories` |

All eight requests returned 200 with matching prompt and output token
counts and zero cache reuse. The photo answer stayed byte-identical.
The document punctuation changed in one option-on run when it occupied
slot 2; it matched the option-off answer in the controlled slot-1 pair.
Slot assignment is a plausible contributor, but these four pairs do not
isolate it from other batch scheduling changes. Concurrent response
times are retained in the archive and are not used as a speed claim.
The comma-answer run also reported 1,285.9 ms to generate 13 document
tokens, versus 419.3 to 419.5 ms in the other three runs. Its prompt
read and wall time were comparable, so the extra time appears in the
decode stage. Estimating decode start as response finish minus reported
generation time, that run overlapped the photo request for about 972 ms;
the other three overlapped it for about 40 ms. This estimate includes
any scheduling wait counted in generation time. The logs do not show
which kernels ran together.

The three ordinary model loads took 15.1 to 16.5 s. One option-off load
took 50.6 s for an unknown reason; its warm-up is excluded from request
timing. Post-run SM clocks were 1,620 MHz, GPU temperatures 36.31 to
36.81 C, and GPU allocation 36,455 to 36,463 MiB. The private 52-entry
archive has SHA-256
`5a7b110adbb77070c631bb1c6f27fd5b6e4628a552c0540c42b8912ae2ae1ba5`.
It includes exact inputs, configurations, responses, server logs, GPU
samples, candidate source and file hashes. All temporary containers and
the copied test binary were removed; the installed API returned 200.

Two further option-off probes tried to place the document in slot 2.
Sending the photo 300 ms earlier, then warming the photo before a second
concurrent pair, both left the document in slot 1 and returned the same
hyphenated answer. Their 32-entry private archive has SHA-256
`b366dff96da7e85db6079b0819bf1b16ce1de449657b67a71b3b49ee1c0c7797`.
One model load took 27.1 s versus 16.4 s for the other, with no known
cause; neither load is part of request timing. Both temporary containers
and the copied binary were removed, and the installed API returned 200.

Source inspection explains why client timing cannot pin a slot: media
encoding precedes generation admission, while `pick_slot` favors held
prompt prefixes and slot ownership. The existing batch conformance check
compares text-token windows and does not exercise image embeddings.

One direct engine-protocol pair then assigned the photo to slot 1 and the
document to slot 2 with the option off. The prompts came from the running
API's template and tokenizer; their 504 and 494 image-pad tokens matched
the guarded encoder's embedding rows. `BADM 0 1`, `BADM 1 2`, and
`running=2` confirm both slots were active. The photo decoded to
`Dakota Digital` and the document to
`Cigars - Pipes - Lighters - Smokers Accessories`. Both prompts had zero
cache reuse. The engine read the 13.98 GiB GPU weight share in 14.5 s;
this load is excluded from request timing. The private protocol archive
has SHA-256 `d66d8379ac3680abb4aa0c2eb2711cf2101d22cc0d9ac79866e89f5c29d552b0`.
The 20 MB temporary embedding files were hashed and removed. The installed
API remained healthy and no temporary container remained.

A matched direct pair enabled the option with the same prompts, embeddings,
slot assignments and sampling settings. Both answers had exactly the same
token IDs as the option-off pair. The document again answered
`Cigars - Pipes - Lighters - Smokers Accessories`. The option-on engine
read its GPU weight share in 19.2 s, compared with 14.5 s for the preceding
option-off load; the cause of the startup spread is unknown. Its prompt
reads took 778 ms for the photo and 772 ms for the document, versus 826 ms
and 817 ms with the option off. These two sequential runs are a diagnostic
check, not an ABBA speed result. The private option-on archive has SHA-256
`52b4c24080f81fb865972f00dc66040f9a0557d42213f5b1e1f8702b620db6e6`.
Temporary embeddings and containers were removed; the installed API stayed
healthy.

Source inspection shows that enabling the option skips the turn checkpoint
after the image checkpoint, changing how the short text tail reaches batch
windows. This matched pair did not reproduce the earlier comma answer, so
the available evidence does not attribute that HTTP result to the option.
The HTTP service encodes images before generation admission, serializes GPU
encoding, and assigns slots after checking their held prompts. Those steps
allow a different admission schedule from the direct protocol pair. The
existing `batch_identity.py` and C++ batch check use text-only prompts and
do not establish vision parity during overlapping decode.

One option-off protocol run paired the same document with a 39-token text
prompt that generated 128 tokens. The document stayed in slot 2; 12
companion tokens were emitted between its first and last generated tokens.
Its 13 token IDs matched the earlier direct pair exactly, including the
hyphenated answer. It read 524 prompt tokens with zero reuse in 822 ms and
generated the answer in 517 ms. The engine read its GPU weight share in
14.2 s, outside request timing, at a 250 W power limit. The private
archive has SHA-256
`5263f2c91d262866c8e7cc0f89f7d686d1620adaed312c8b392949093f2570ba`.
The temporary embedding and container were removed; the installed API
remained healthy. This one text-plus-image overlap case does not cover two
image requests or reproduce the anomalous HTTP schedule.

The engine reads each request's image rows through the same session
`prefill_embeddings` path; the second image has no separate batch mode.
One option-off direct pair then asked the same photo for a longer answer.
Both images used the earlier embedding hashes, and the photo produced 128
tokens. Twelve photo tokens were emitted during the document's answer.
The document's 13 token IDs again matched the reference exactly. Its
prompt read took 817 ms and generation 518 ms, with zero cache reuse.
The GPU weight share loaded in 15.0 s at a 250 W power limit. The private
archive has SHA-256
`c5a63b1806ef5d7c5442c28f7b44b4bba7933c01d8a1e74b29c974121d972a23`.
The temporary embeddings and container were removed; the installed API
remained healthy. This controlled pair does not recreate the earlier
HTTP admission schedule, so it leaves that one outlier unexplained.

The archived API and direct runs use the same model, 4,096 context,
FP16 K/V, two slots, photo/document prompts, output limits, seed and
temperature. The direct protocol precomputes the image embeddings and
names each slot; the API encodes before admission and assigns slots after
that work. The outlying API document generated for 1,285.9 ms, about
866 ms longer than the other three runs, while its answer length stayed
at 13 tokens. A photo prefill arriving during its decode is a plausible
cause of the wait, but the archived logs do not prove that ordering.

## Staggered API pair with the guarded cache

One loaded process per checkpoint setting used the current guarded
4 GiB FFN cache build, the same two image requests and a warm-up. The
document request began first; the photo began 1.05 s later. Both photo
answers stayed ` Dakota Digital`. Both document requests returned HTTP
200 and stopped after nine tokens with ` Cigars - Pipes - Lighters`,
instead of the earlier 13-token answer. Prompt reuse was zero.

| Checkpoint setting | Document prompt | Document generation | Document wall | Photo wall |
| --- | ---: | ---: | ---: | ---: |
| Off | 859.8 ms | 1,429.4 ms, 9 tokens | 2.592 s | 1.540 s |
| On | 786.9 ms | 1,422.1 ms, 9 tokens | 2.511 s | 1.494 s |

A serial repeat in the option-on process returned the full 13-token
answer, with 514 cached prompt tokens. This pair does not isolate the
FFN cache from request scheduling. It does show the nine-token result
with the checkpoint option both off and on. The off process took 51.5 s
to load GPU weights, versus 15.1 s on; startup is excluded from the
request table. The RTX 8000 power limit was 250 W. The private input,
configuration, response and log archive has SHA-256
`f59bb132691aa9a4ae30ef950850be6263bef0924f88e7ff13ee30aca0a32ae5`.
Both temporary containers and the copied sidecar were removed. The
installed API returned HTTP 200 with 27,746 MiB GPU memory free.

A build from the same source with `SANDSTONE_TURING_FFN_CACHE=OFF` then
served the same warm-up and staggered pair with the checkpoint option
off. The document again stopped after nine tokens with the same shorter
answer. Its prompt took 896.9 ms and nine-token generation took
1,419.8 ms; the photo answer stayed ` Dakota Digital`. A serial
document repeat returned the full 13-token answer with 517 reused prompt
tokens. All requests returned HTTP 200. This excludes the guarded FFN
cache and checkpoint option as necessary causes of the shorter answer;
it does not identify which overlap behavior changes the token choice.
The cache-off process loaded in 51.6 s, another slow startup outside
request timing. Its source build option was restored to on and its
original binary hash after the check. The expanded private archive has
SHA-256 `c23ad5e8de410f824f89ace4035b27917b8f43171d6d2ff19cdca0c99259c26a`.
No temporary container or duplicate binary remains; the installed API
returned HTTP 200 with 27,746 MiB GPU memory free.

## Queued control and gap trace

The exact guarded binary then served the same warm-up and 1.05-second
stagger with one running slot. The document returned the full 13-token
answer with zero reuse. The photo returned ` Dakota Digital` after it
queued. All three requests returned HTTP 200 at a 250 W limit.

| Slots | Document answer tokens | Document prompt | Document generation | Document wall |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 13 | 876.9 ms | 608.1 ms | 1.868 s |
| 2, diagnostic rerun | 9 | 864.1 ms | 1,426.7 ms | 2.593 s |

The diagnostic settings differ, so these times identify the gap and do
not establish a performance A/B.

The one-slot archive has SHA-256
`61988d820b74618519d17fdd1f18fe7f4703a1248df19ec99cb4f81e30305d53`.
The server tokenizer maps the short visible answer to eight token IDs
that match the first eight IDs of the earlier direct full-answer run.
The API reported nine completion tokens, consistent with an early stop;
the actual short-run token IDs were not logged.

The two-slot rerun enabled the existing gap recorder. Its 75 trace
events had zero drops. The document's decode gap report includes
894.2 ms attributed to command handling and five GPU-window waits of
55.0 to 81.3 ms. The command gap aligns with the photo prompt arriving
during document generation. The trace has no slot labels, so it cannot
identify the first differing model operation. `decode-timing` was
unsupported by this model and was skipped. The private configuration,
responses, logs and trace archive has SHA-256
`6619bce3ed4930787e1c58e7b5e875249a1ae6e398785a44ca91842945d4afed`.
The diagnostic container and copied sidecar were removed; the installed
API returned HTTP 200 with 27,746 MiB GPU memory free.

## Direct-engine token control

The guarded engine was then run directly, without the API, using fresh
image embeddings from the installed sidecar. Both runs used two available
slots, FP16 KV, context 4096, temperature zero, seed 42 and the same
document prompt in slot 1. The solo run generated the complete 13-token
answer. In the staggered run, the photo was admitted to slot 0 after the
document emitted eight tokens. The document emitted one more text token
(`471`, the separator) and then stop token `248046`: ten engine tokens
instead of the solo run's thirteen. Its first changed token was the
tenth, where the solo run emitted `4245`. The photo admission and prompt
read were logged before the stop. This reproduces the early stop in the
engine protocol; API response handling is not required. The exact
timing and length differ from the earlier nine-token API response.

The raw protocol, scripts, sidecar log, engine stderr and input hashes
are in the private archive with SHA-256 `ca58114d2eed1743a173bfea5933966b698de78f22009ee69ee1352efc73daf7`.
The temporary embedding files and containers were removed. The installed
API still returned HTTP 200, with 7.4 GiB disk space free.

## Mixed-window bypass screen

A private diagnostic build made a dense session with image positions
ineligible for mixed batch windows. The same direct-engine stagger still
changed the document's tenth token: it emitted `12829` instead of the
solo control's `4245`, then stopped at token eleven. This bypass is not
a fix. It changed the answer and timing, so the run cannot identify the
first faulty operation, but a mixed batch window alone does not explain
the early stop. The image prompt read and its interaction with ongoing
decode remain candidates. The build, patch, exact output and hashes are
in the private archive with SHA-256 `c8ca5269459a0055b635f5bb3f7076ef7c1a79f61a0f122915683c753ca672ba`.
The source and engine binary were restored to the original hash; the
temporary files and containers were removed. The installed API returned
HTTP 200 and 7.4 GiB disk space remained free.

## Pooled-state isolation and repair

With `logprobs=5`, the document's first nine token distributions matched
its solo run exactly. At token ten, solo picked `4245` at log probability
`-0.004776`; the stagger picked stop token `248046` at `-1.166199`,
with `4245` outside the top five. A one-token photo request finished
before the document made the same wrong pick. A short text request in
slot 0 also changed the document, restarting its opening words. The
trigger is therefore broader than image embedding work.

Swapping the slots (document in slot 0, photo in slot 1) preserved the
13-token answer. Disabling the KV pool also preserved it. Backing every
pooled position in advance still stopped at ten tokens, while giving
every pooled session an alternate recurrent-state buffer preserved all
thirteen. These short controls point to the pooled sessions' pending
recurrent rows in shared window scratch. They do not prove the exact
device write that changed those rows. The raw controls are in the
private `isolation-evidence.tar.gz` archive beside the earlier files,
SHA-256 `186b2145ccee8e4f6ada92406fbdb2c1e4ad09e8336f3fc325606ae6dea9ab54`.

The dense session now commits a pooled, non-drafting slot's kept rows
before another slot can use the shared scratch. On the RTX 8000, the
exact source patch built and returned thirteen document tokens in both
solo and staggered direct-engine runs. Their per-token log probabilities
were identical, and the solo values also matched the original build.
The short API stagger returned HTTP 200 for both requests: the full
document phrase (13 tokens) and ` Dakota Digital` (3 tokens). All runs
used FP16 KV, context 4096 and a 250 W limit. The private
`eager-vision-evidence.tar.gz` archive has the patch, build logs,
configuration and raw outputs, SHA-256
`9bd5f56ae337788f141c0040c42a7e045d28959b22bbd11be29d39e03ca1ad23`.
The installed API remained on its original binary and returned HTTP
200; temporary containers and embedding files were removed.

The short slot-0 text interruption also returned the full 13-token
document answer with token log probabilities identical to solo. Its
private evidence archive has SHA-256
`1110579c922cb3b5f6da37aa5b9ec873dbdc0a972d0ab1cb43d7a8e714d61253`.

The saved solo controls took 455.1 ms before the fix and 455.3 ms after
it for the same 13 tokens. One run per build cannot resolve decode cost.
A short `--spec 2` vision check built the exact patch, then stopped at
model load: this Qwen backend requires vision without drafting. It never
reached image inference. The private `mtp-guard-evidence.tar.gz` archive
has the configuration, build and rejection logs, SHA-256
`e8a72aaefe9c5664983f9d7447da179f104628738b071987683c9e05ad565826`.
The original test binary and installed API were healthy after cleanup.

The [cache pair](turing-vision-ffn-cache.md#pooled-fix-photo-pair) and
[media-only overlap](turing-vision-stage-map.md#pooled-fix-overlap-with-media-only-checkpoints)
now include this fix. Keep both options off by default pending wider
concurrency checks. Owner TBD: Windows and Blackwell runtime checks.

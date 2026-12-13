# RTX 8000 vision fast-path plan

Created 2026-12-11. Review 2026-12-18. Owner: agent.

## Decision to make

Find the fastest qualified Qwen3.8-27B image path on the RTX 8000, measured
from an uncached API request to its complete answer. Preserve the Blackwell
reference and model-agnostic serving code. Do not select a new default from a
small accuracy slice.

The resident encoder and 512-image-token setting are already measured in the
[vision execution plan](turing-vision-plan.md). The current Turing FP16 matrix
experiment reduces a 494-token image encode from 255 ms to 77 ms and three
matched API responses from 1.342 to 1.163 s (13.34%). Its ten TextVQA answers
retain the same 8/10 case-insensitive diagnostic score; one answer changes
capitalization. The later [sm_75 default](../precision/turing-vision-default.md)
uses wider image quality evidence. Its [precision record](../precision/turing-vision-fp16.md) holds
the exact build, comparisons and evidence checksums.

In the paired 30-document screen, FP16 native prompt work averaged 975.227 ms
and complete HTTP wall time averaged 1316.654 ms. A separate sidecar check of
three documents took 93 to 109 ms per image. These timers cross process
boundaries, so their difference is a lead for profiling rather than an
identified stage. The installed llama.cpp run averaged 1.234 s on the common
last nine TextVQA questions, with different model quantization. Treat it as
an operational comparator, with accuracy reported alongside speed.

## Work and gates

| Step | Work | Evidence needed before proceeding |
| --- | --- | --- |
| 1. FP16 candidate, complete | The guarded sm_75 build passed conversion parity and reproduced the earlier candidate's embedding bytes. The sm_120 option-off build compiled. | The source, binary and test evidence are in the [precision record](../precision/turing-vision-fp16.md). Blackwell runtime remains untested. |
| 2. Initial image quality, complete | BF16 and FP16 kept the same scores on ten TextVQA, 30 MMStar and 30 DocVQA questions at the same 512-token budget. | Per-case answers and fixture hashes are retained privately. The small screens do not qualify a new default. |
| 3. Measure the remaining path | Time API media preparation, resident encoding, embedding-file write/read and hash, row upload/conversion, shared model prefill and decode. Use wall clocks at process boundaries and CUDA events inside GPU stages. Start with one ordinary image and one dense-text document at 512 image tokens; add 1024 only if the result changes the decision. | All stages have a defined start and end, and their totals reconcile with complete HTTP time within timer error. Record token counts, prompt reuse, peak VRAM and cold startup separately. |
| 4. Screen one bottleneck change | Pick the largest avoidable stage from step 3. If image-specific handoff dominates, remove a redundant copy or hash pass through the existing image interface. If shared model prefill dominates, target its measured kernel or scheduling cost for both image and text prompts. Revisit encoder operations only if their remaining measured share justifies it. | Operation-level parity, a short RTX 8000 profile and matched uncached API A/B show a gain beyond run spread. Check text decode before retaining a shared-kernel change. |
| 5. Qualify and deliver | Expand quality coverage for the selected arithmetic and image budget, repeat one ABBA API comparison against the current FP16 candidate and one against BF16, and run a matched llama.cpp check with the same image bytes and request settings. Check startup, repeated requests, error recovery, memory and a text-decode control. | Retain exact revisions, commands, request order, power limit, hashes, per-case quality, wall times and memory in a private evidence bundle. Enable the Turing path only after these gates pass. |

The paired screens kept the same pack, context, FP16 K/V cache, one request
slot, disabled drafting, temperature zero and image budget. All MMStar
answers are identical; one DocVQA answer changes while remaining incorrect
under exact match. The [quality record](../precision/turing-vision-fp16.md#broader-image-screen)
keeps the selection and archive checksums. Later wider coverage supports
the [sm_75 default](../precision/turing-vision-default.md). The text quality suite is a control for changes
that reach text kernels; vision answer tests must exercise the image path.

The 30-document screen put reported prompt work at about 975 ms per
request in both builds, compared with 1.317 s complete wall time for
FP16. Three selected images took 93 to 109 ms in a separate resident
sidecar run. The later [stage screen](../precision/turing-vision-stage-checkpoint.md)
measured image prefill at 652 ms for the photo and 632 ms for the document;
embedding-file read and hash together took under 10 ms in each request.
The image-prefill span includes row upload, conversion and model work.
Use the existing GPU profile to narrow that span before another full
request benchmark.

## Next measurement and implementation decision

1. Use one fixed document and a text prompt with the same uncached token
   count. Repeat each twice in one loaded service. This controls the amount
   of model prefill work and screens the extra cost of image preparation.
   Keep answer generation out of this comparison by recording prompt time
   separately. Exact token counts and the image-row count go in the record.
2. Add temporary native timing around embedding-file read, the full-buffer
   hash and `prefill_embeddings`, with a matching text-prefill timer. Within
   prefill, time row upload/conversion and the model layers. Attribute GPU
   work with CUDA events; keep diagnostic synchronization out of the
   production comparison build. Measure API media handling and sidecar
   encoding with their existing timers. Preserve the raw trace privately.
3. If image-specific preparation accounts for the gap, test one removal of
   redundant memory traffic through the current image protocol. Retain the
   image identity semantics used by prompt caching. If the shared layers
   account for most time, use the existing Turing prefill profiles to choose
   one kernel or scheduling change and measure its effect on text as well.
   Reject any candidate that moves the cost elsewhere or slows decode.
4. Run two short fixed-image checks per change. Use a single loaded process
   for quick timing and answer comparisons. Once a candidate is stable and
   a default change is under consideration, run one fresh-process A/B/B/A
   API comparison and the affected parity and quality checks. Use the
   existing 30-item image screens at that decision point, then expand
   coverage before making it the default.
   Compare the final candidate with installed llama.cpp on matched image
   bytes, request settings, answer lengths and per-case accuracy.

The stage table for one photo and one document is in the linked screen.
The remaining implementation choice should use its stage timings and the
existing GPU profile. A candidate needs a repeatable complete-response
gain larger than the observed run spread, unchanged image scores on the
frozen screens and no text-decode loss.

The [stage and checkpoint screen](../precision/turing-vision-stage-checkpoint.md)
now reconciles the native prompt timer with complete wall time on one
photo and one document. Image-row prefill used 652 and 632 ms; file read
and hash together used under 10 ms. Disabling checkpoints merged two
post-image text-prefill calls and saved 52 and 48 ms in one pass, but
forfeited reuse. The next short experiment should retain the media
checkpoint while skipping the turn checkpoint on image requests.
The [media-only prototype](../precision/turing-vision-stage-checkpoint.md#media-only-checkpoint-prototype)
kept the first photo and document near the cache-off timing and reused
524 prompt tokens on a consecutive repeat. That prototype still split the
remaining text on the repeat.
The [off-by-default setting](../precision/turing-vision-stage-checkpoint.md#off-by-default-setting)
now covers both new and resumed image prefixes. A short RTX 8000 run kept
the photo, document and text answers and served a consecutive photo repeat
with 524 cached tokens in 0.220 s.
The [two-image and multi-turn screen](../precision/turing-vision-stage-checkpoint.md#two-image-and-multi-turn-screen)
kept answers byte-identical and reused 1,035 tokens on an immediate repeat
with the option enabled. Its two-image answer hit the output cap.
The [completed mixed screen](../precision/turing-vision-stage-checkpoint.md#completed-two-image-and-mixed-answer-screen)
returned `Dakota Digital; LSE` for the two-image prompt and kept four
answers byte-identical with the option toggled. This supports a wider
quality check, while the option remains off by default.
The [matched photo timing](../precision/turing-vision-stage-checkpoint.md#matched-photo-timing)
then found a 37.3 ms (3.7%) mean complete-response gain across four
fresh-process A/B/B/A legs on one pinned image. The
[frozen image screen](../precision/turing-vision-stage-checkpoint.md#frozen-photo-and-document-screen)
then kept all 30 photo and document answers byte-identical with the option
toggled. The [paired answer-token check](../precision/turing-vision-stage-checkpoint.md#answer-token-probability-check)
matched the API's reported photo and document log probabilities exactly;
the [two-slot screen](../precision/turing-vision-concurrency.md) then found
one punctuation change with much longer estimated decode overlap. Matched
slot-targeted option-off/on pairs and two sustained-overlap pairs, with
text and image companions, kept the document's tokens equal. The option
remains off while the HTTP outlier and cross-platform behavior are checked.

## First document prompt trace

One DocVQA image produced 494 visual rows and 525 total prompt tokens with
no reported prompt reuse. At the 250 W RTX 8000 limit, an unprofiled
matched-token screen reported image prompt times of 973.4 and 972.8 ms;
text prompt times were 965.3 and 910.2 ms. The text spread prevents a
reliable estimate of image-only overhead from this pair. A separate native
loop measured the engine's full-buffer FNV-1a hash at 7.874 ms per pass
over 10,117,120 bytes, with the input already in memory.

A single CUPTI capture of the document request separates the resident
encoder process from the text engine. The API reported 1035.4 ms of prompt
work and 1589.5 ms of complete HTTP wall time under profiling. The encoder
request has 415 GPU kernels totaling 65.6 ms. Between the engine's first
prompt kernel and first decode graph, 8075 GPU kernels total 1084.0 ms over
a 1100.8 ms span. CUPTI reported zero dropped records. It adds overhead,
so these totals are attribution evidence rather than an unprofiled latency
comparison.

| Engine prompt GPU work | Kernel time | Share of selected kernel time |
| --- | ---: | ---: |
| NVFP4 MMQ products | 876.9 ms | 80.9% |
| MMQ stream-K fixups | 10.8 ms | 1.0% |
| Prefill attention kernel | 6.1 ms | 0.6% |
| Other kernels | 190.1 ms | 17.5% |

The 876.9 ms consists of 707.9 ms in the main 128-wide MMQ kernel,
92.9 ms in 8-wide kernels and 76.2 ms in 24-wide kernels. It spans image
rows and the request's text portions. File read, host-to-device transfer,
API media handling and CPU scheduling are not isolated by this capture.
The private host record retains the exact request, response and two trace
files. Engine trace SHA-256:
`c819b9901004c7bdc5c4c3c53c3945bc1b48f4a81d97b9d61599a1dd9016eca0`.
Encoder trace SHA-256:
`7def0aadd009089090d4f31254d83641e9bba82ddefa9f17a577df51efb24ddf`.

The [480-row experiment](../precision/turing-vision-prompt-480.md) now
screens the real 494-row product shapes and runs a short API comparison.
Its 30 document answers match the previous FP16 encoder run. The build
option remains off while broader quality, a combined BF16 comparison and
cross-platform checks are pending. A matched short ABBA check and text
decode control now pass on the target.

Two more single-request CUPTI screens used a synthetic fine-print image
and a pinned TextVQA photo at the same 512-image-token cap. Both answers
matched their saved earlier responses, with zero reported prompt reuse.
The photo bytes match the frozen dataset manifest. Selected GPU kernel
times across the three image contents are:

| Image | Prompt tokens | Encoder request | Engine prompt | NVFP4 MMQ share |
| --- | ---: | ---: | ---: | ---: |
| DocVQA document | 525 | 65.6 ms | 1084.0 ms | 80.9% |
| Fine-print fixture | 520 | 65.6 ms | 1054.0 ms | 80.6% |
| TextVQA photo | 534 | 56.0 ms | 1041.0 ms | 80.4% |

Each engine window has 8075 kernels. The photo's MMQ products took
837.1 ms, stream-K fixups 10.3 ms, prefill attention 6.0 ms and other
kernels 187.5 ms. CUPTI adds overhead, so these numbers attribute work
but do not compare unprofiled latency. The photo's first HTTP request
overlapped model loading and cannot reconcile steady-state wall time.
Its trace reports zero dropped records; the fine-print trace's drop count
was not captured. The private 12-entry fine-print archive has SHA-256
`a6c140972ac36a5f1c993f53479ffe74c7f6fd7dd8cf1db95eb0210f8b0c481d`;
the 13-entry photo archive has SHA-256
`981b9736da2183f7f444d9a5aecf6c315dc54b4eb81334a852bc7b4bfdf93f49`.
API media handling, file transfer and CPU scheduling still need a
steady-state wall-time reconciliation.

## Remaining work in the 480-row path

One photo request on the final option-on build used the same pinned image
and request. It started after model load, returned the same answer and
reported 534 prompt tokens with no reuse. Its complete HTTP wall time was
1.544 s under CUPTI, which is not an unprofiled A/B result. The selected
engine window contained 8579 kernels and 1022.9 ms of kernel time:

| Engine prompt group | GPU kernel time |
| --- | ---: |
| NVFP4 MMQ in selected window | 378.4 ms |
| FP16 GEMM products | 215.3 ms |
| NVFP4-to-FP16 weight conversion | 192.1 ms |
| FP16 activation conversion and output scaling | 31.4 ms |
| Stream-K fixups and prefill attention | 15.2 ms |
| Other kernels | 190.4 ms |

The conversion and FP16 GEMM each ran 189 times. The weight conversion
alone is a material part of the new path, but the current FP16 scratch
reuses one matrix buffer. Keeping all 189 FFN matrices as FP16 would need
about 31.4 GiB beyond that scratch; the observed free GPU memory with the
original API resident was about 27.8 GiB. First screen a faster conversion
kernel without increasing persistent weight memory. Compare its outputs
bitwise, measure both real FFN shapes in a short operation test, and keep
it only if a short uncached photo check clears timing spread. The private
15-entry host archive has SHA-256
`19332c180ffdb14a605f6b7e7e1484f23acbc8db2248ef12e9b53336b3c4be4d`.
Its traces report zero dropped records. A wider quality run remains a
default-change gate.

The [paired conversion screen](../precision/turing-vision-prompt-480.md#paired-weight-conversion-screen)
now checks a two-value weight kernel at the real FFN value count. It is
bitwise equal to the old conversion and faster in the short operation
probe. Three uncached image requests kept their answers and took 73 to
94 ms less complete wall time in one baseline-then-candidate pass. This
is a reason to continue qualification, not an ABBA performance claim.
A short shared-text check also kept its answers on a 1178-token prompt
and a 64-token decode control. The long prompt gained 33.5 ms in one
pass; reported decode time differed by 1.4 ms. The
[precision record](../precision/turing-vision-prompt-480.md#paired-weight-conversion-screen)
retains the evidence and limits.
The exact combined build kept the same 8/10 case-insensitive score on
the frozen TextVQA ten-image slice. Nine answers matched the earlier FP16
encoder run byte-for-byte; one changed capitalization only. This small
screen does not establish a default quality decision.
The newer off-by-default projection experiment also keeps 8/10 on those
ten images and matches all 30 saved DocVQA answers, retaining 25/30.
Its [precision record](../precision/turing-vision-prompt-480.md) includes
the short operation and API screens, binary hashes and private evidence.

## Test cadence and decision rules

Use a quick loop for each local change: the affected parity test, one
fine-print image, one ordinary image and at most three warm API requests
in one loaded process. Stop when a candidate fails parity, changes an
answer unexpectedly or shows no gain beyond timing spread. Run a 30-item
screen only when the code is stable enough to consider as a default. Run
the longer paired quality set and ABBA comparison only after that screen
passes. Keep the existing 480-row measurements as evidence; do not repeat
them merely to fill the cadence.

Record the RTX 8000 power limit (250 W in the current evidence), GPU clocks
and temperature with each performance run, since cooling changed during
earlier measurements. Compare the same images and request order with prompt
reuse disabled or measured. Report first requests separately from warmed
ones. An encoder change is worth further work only if its achievable wall
gain exceeds run spread and its quality cost is acceptable. At 1.163 s per
response, even removing all 77 ms of the measured encoder would save at most
about 6.6% of that response; profiling may therefore redirect work to prompt
prefill or image transport.

If the 512-token budget fails document OCR, test a higher budget for those
images and report its latency rather than lowering the default quality bar.
Keep the FP16 build option off until the wider paired check supports it. The
rollback is the current BF16 build and resident sidecar configuration.

The [matched projection check](../precision/turing-vision-projection-qualification.md)
found 31.970 ms on
one photo and 26.782 ms on one document. The 64-token text control was
unchanged within timing spread, and saved BF16 answer comparisons retained
25/30 DocVQA and 8/10 TextVQA scores. These checks are complete; repeated
long runs are deferred until a default-change decision.

The [retained-weight operation screen](../precision/turing-vision-projection-qualification.md#retained-weight-operation-screen)
matched the ordinary FP16 output and beat MMQ by 10.17% for one projection.
The 32 eligible weights need 320 MiB for an estimated 0.77 ms of direct
operation savings per image. A guarded build passed one image smoke check;
its code was not retained. The [FFN operation screen](../precision/turing-vision-projection-qualification.md#retained-ffn-weight-screen)
found about 0.7 ms of conversion per 170 MiB matrix. The guarded
[4 GiB cache screen](../precision/turing-vision-ffn-cache.md) saved 13.354 ms
on one matched photo while retaining 4080 MiB. The
[admission-aware cache](../precision/turing-vision-ffn-cache.md#admission-aware-cache)
now fits the shared-host 64K configuration with 19 matrices retained.
The 378.4 ms MMQ figure is from the earlier converter trace; its late
calls may include decode. The [current photo trace](../precision/turing-vision-projection-qualification.md#current-photo-kernel-screen)
places the largest product time in FP16 GEMM. The
[short FP16 screen](../precision/turing-vision-fp16-screens.md)
found no algorithm gain. Next action, owner agent: isolate the
[concurrent answer change](../precision/turing-vision-concurrency.md#staggered-api-pair-with-the-guarded-cache).
The
[short final-build check](../precision/turing-vision-ffn-cache.md#short-answer-identity-check)
matched one photo, one document and a 64-token text response. Broader image
and KLD quality checks remain gates for a default. A
[64K shared-host check](../precision/turing-vision-ffn-cache.md#shared-host-64k-memory-check)
failed K/V-pool admission with the earlier fixed 4 GiB cache.
Review the decision on 2026-12-18. Owner TBD: Windows and Blackwell runtime
checks, concurrency and equal-precision comparison against llama.cpp.

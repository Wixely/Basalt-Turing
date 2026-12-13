# Turing 256K MTP comparison

Measured 2026-12-09. Review 2026-12-16. Owner: agent.

Sandstone uses 31.50% less total request time than the installed llama.cpp
MTP configuration on this full-context timing fixture. Mean time to first
token is 801.91 versus 1170.43 seconds; the remaining 255 tokens take
12.91 versus 19.11 seconds. Prompt processing accounts for 98.42% of
Sandstone's request time. Semantic quality across 256K remains unverified.

## Configuration and provenance

Both engines use one RTX 8000 at 250 W, unlocked clocks, context 262144,
FP16 K/V, one running request and GPU-resident dense matrices. There are
no expert tiers, vision or prompt reuse. The idle API is absent during
measurement. Other applications are left alone.
Sandstone retains host embeddings, as in the earlier engine comparison.

Sandstone uses the [wider MTP runtime](turing-wide-mtp.md), source
`79ce80fa`, with documentation at `3726cebb`. Its frozen executable
SHA-256 is
`fa4bfbd4e43552873a7d655185d2cedd8f5aebb81166cbf9e33c7be9b4d8be76`.
The native arguments are `--spec 3 --max-context 262144 --kv fp16
--max-running 1 --prompt-cache 0`. Width three permits two draft tokens
and the anchor; the existing policy can select fewer rows.

llama.cpp is the existing build 12977, commit `1579b0254`, with its
installed Q4_K_M GGUF and embedded MTP tensors. It uses
`--ctx-size 262144 --parallel 1 --gpu-layers 99 --flash-attn on
--cache-type-k f16 --cache-type-v f16 --threads 8 --no-context-shift
--no-webui --spec-type draft-mtp --spec-draft-n-max 3 --metrics`.
Its maximum three drafts permit four-token verification. Batch defaults
remain 2048 logical and 512 physical tokens; native prompt chunks are 4096.

The existing NVFP4 pack and GGUF differ in quantization and continuation.
This compares these engine configurations; it does not establish equal
model quality. Model provenance follows the
[earlier comparison](turing-llama-mtp.md). No model or image is downloaded.

Both receive the same pretokenized repeated-document prompt: 261880 input
tokens and 256 output tokens, temperature zero, seed 42, normal EOS.
Eight context positions remain reserved by the native admission guard.
The HTTP request asks for token IDs so complete outputs can be checked.
Tokenization and fixture construction are excluded from request timing.

## Stage timings

Seconds, in ABBA order. Each fresh process handles one cold request,
with filesystem caches retained. Startup includes container launch
through readiness, polled every 200 ms. Request timing begins afterward.

| Stage | Sandstone A1 | llama.cpp B1 | llama.cpp B2 | Sandstone A2 |
|---|---:|---:|---:|---:|
| Startup to ready | 17.756 | 32.181 | 32.143 | 16.952 |
| Request to first token | 801.611 | 1170.700 | 1170.168 | 802.211 |
| Remaining 255 output tokens | 12.948 | 18.955 | 19.271 | 12.880 |
| Total request | 814.560 | 1189.655 | 1189.438 | 815.091 |

| Stage | llama.cpp mean | Sandstone mean | Time reduction |
|---|---:|---:|---:|
| Startup to ready | 32.162 | 17.354 | 46.04% |
| Request to first token | 1170.434 | 801.911 | 31.49% |
| Remaining 255 output tokens | 19.113 | 12.914 | 32.43% |
| Total request | 1189.547 | 814.825 | 31.50% |

These are client spans: native IPC versus streamed HTTP on loopback.
First-use work remains included. Native internal prefix timers exclude
the final prompt token and first selection, so they are retained as
evidence rather than substituted for complete TTFT.

Native internal prefix times are 801.476 and 802.076 seconds; decode
timers are 12.9421 and 12.8735 seconds. There are 117 and 115 verification
windows, respectively, including 138/176 and 140/176 accepted/offered
drafts. Decode time per window is 110.616 and 111.943 ms, including
draft work. Both produce the same complete token sequence despite
different counters. The policy uses measured costs; the source of the
counter difference has not been isolated.

llama.cpp's server prompt timers are 1170.627153 and 1170.125591 seconds;
decode timers are 18.945918 and 19.264478 seconds. Both accept 162 of 278
drafts. Its reported throughput uses 255 subsequent timed tokens even
though the prediction count is 256.

## Validation and limits

Every request has 261880 input tokens, 256 output tokens, zero reuse,
length termination and no truncation. Both native runs match all
256 frozen FP16 single-token IDs, including the first `T` record and
all subsequent `BT` records. Both llama.cpp runs match their own full
256-token sequence and streamed content. Outputs differ between engines.

Total request spread is 0.065% for Sandstone and 0.018% for llama.cpp.
The llama.cpp decode pair differs by 1.65%; its cause is unisolated.
Two processes per engine and one repeated-document fixture limit coverage.
The measurements do not qualify concurrency, other packs or long-context
semantic accuracy.

Telemetry has 2016 two-second samples, peaks at 59.81 C and 34565 MiB,
and reports a 250 W limit throughout. No sample reports software or
hardware thermal slowdown. Busy samples include 1590, 1605 and 1620 MHz;
unlocked clocks and sub-sample changes remain part of the measurement.

## Serving and next work

The API is restored at FP16, context 4096, one running request and
maximum verification width three. Docker configuration and host settings
match their snapshots; executable and profile checksums are unchanged.
The running process is checked directly for the qualified executable
checksum and these arguments. Health reports the model loaded.
Benchmark containers remove themselves; shared pruning is not used.

The [paired current-revision comparison](turing-256k-mtp-policy.md) finds
that MTP off uses 3.45% less total time for this short answer. The
[paired prompt profile](turing-256k-current-profile.md) attributes most
of MTP's extra prompt cost to the main model's last layer. The resulting
[six-warp qualification](turing-prefill-six.md) records the next gain.
Owner agent: reprofile it and measure FFN matrix work. The earlier
[non-MTP measurements](turing-prefill-addresses.md) are from another
revision/session and cannot isolate MTP's prompt cost.
Owner TBD: long-context semantic quality, matching chat-reference quality
and Windows runtime qualification.

## Evidence

Private `wide-256k-*` records retain the driver and client sources,
exact commands, input hashes, raw protocol/SSE, counters, stage timers,
telemetry, token checks and restoration checks. They exclude model
payloads and private service configuration from the evidence archive.

The off-machine archive and all 280 manifest entries verify. Archive
SHA-256:
`34233593bbb97e65fefff6c4ff36b7d7474cc96d4afffcb23dd1c00b87c5f699`.
It also holds the decoded-weight follow-up's evidence. After verification,
temporary traces and retired prototypes are removed from the host,
reclaiming about 369 MiB. The archive, qualified runtime and rollback
runtime remain; no benchmark containers remain.

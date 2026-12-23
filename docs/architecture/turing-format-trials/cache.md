# Reusing system prompts across chats

## Reusing a system prompt

The engine can save a checkpoint after the system turn, before the
user's first question. This is separate from the FFN weight cache.
With `--prompt-cache 6 --prompt-cache-root 256`, the engine can reuse
a shared system turn of at least 256 tokens. With the documented
2,048-token threshold, the two shorter system turns below did not qualify.

We used the signed lookup with ordinary NVFP4 weights on the same
Quadro RTX 8000 and Qwen3.8 pack. Each fresh engine ran a warm-up,
then five different questions about each of three synthetic inventories.
The inventory was the system turn. We used one slot, FP16 KV, context
4,096, speculative width four, temperature zero, seed 42 and a limit of
24 tokens per reply. We timed from submitting a tokenized request to
receiving its first token. The timings exclude tokenization, HTTP and
engine startup. We ran cache off, 2,048, 256, 256, 2,048, cache off.

Each cell gives mean first-token time in milliseconds for the first
question and then for the four follow-ups. Each setting ran twice.

| Shared tokens | Cache off | Root 2,048 | Root 256 |
| ---: | ---: | ---: | ---: |
| 579 | 780 / 772 | 865 / 872 | 925 / 255 |
| 1,219 | 1,270 / 1,274 | 1,375 / 1,389 | 1,449 / 272 |
| 2,650 | 2,470 / 2,481 | 2,661 / 298 | 2,667 / 296 |

At 1,219 shared tokens the lower threshold cut mean follow-up time
to first token by 80.4% versus the 2,048 threshold. Complete follow-up
answers took 349 ms versus 1,467 ms. The first question took 74 ms
longer to start. At 2,650 tokens both thresholds reused the same prefix.
With the lower threshold, the outgoing conversation copies to host RAM
were 489, 531 and 626 MiB for the three sizes. These are bytes per copy,
not a measurement of peak memory use.

Each run returned the same 75 tokens across the 15 questions. All
answers matched the expected inventory counts. These short retrieval
checks do not establish quality for arbitrary conversations. Lowering
the threshold is worth testing for repeated system prompts. For
unrelated requests the checkpoint cost can outweigh any benefit.
No service setting changed.

The inventory test and its outputs are in
`build/format-lab/cache-trials.tar.xz` with SHA-256
`09016d975c3ba893e2f0ae97ce7f2a2527ff574698d45fbd81e028cf992d079b`.

### Multi-turn replay

We tested five synthetic chats and 18 requests with the same model,
hardware and sampling settings as the inventory test. Each request
allowed up to 128 new tokens. A short editing thread changed a meeting
date. Two events threads shared a 410-token venue handbook. Two
engineering threads shared a 1,105-token release snapshot. The user
corrected attendance, accessibility, build status and review decisions.
Each thread kept its own history. After a warm-up, we ran the five
threads in order in one slot without restarting the engine.

We used the first uncached replies to construct every subsequent turn.
All replays checked the exact prompt IDs before submitting a request.
This isolates the effect of caching on a fixed history. It cannot
measure how different replies might steer a user over a live chat.
A replay can also have to restore a shorter prefix when its last
answer differs from the frozen history.

We ran cache off, 2,048, 256, 256, 2,048, cache off. Times are mean
milliseconds from submission to the first token. The 13 follow-ups
continue their own threads. The two new chats reuse a system prompt
from the preceding chat. The two first uses pay for reading that prompt.

| Setting | All 18 turns | 13 follow-ups | Two new chats sharing a prompt | Two first uses |
| --- | ---: | ---: | ---: | ---: |
| Cache off | 877.3 | 882.7 | 1020.5 | 1018.9 |
| Root 2,048 | 412.5 | 192.4 | 1162.5 | 1147.8 |
| Root 256 | 328.0 | 194.4 | 324.5 | 1206.8 |

Both runs of each setting produced the same tokens. Changing from
2,048 to 256 changed four of 18 answers, all in the events threads.
The budget calculation still gave GBP 150, with different wording.
The draft public notice invented a different arrival time. The first
presentation answer gave a different incorrect hire period. Both
settings got the correct 16:30 to 18:30 period on the next turn. The
accessible-room recommendation kept the correct GBP 28 difference.
The uncached run also made the arrival-time and hire-period errors.
Splitting prefill at different boundaries can change rounding. We did
not isolate the cause of the token differences.

### Comparing 512 with 2,048

After the service release, we ran another ABBA comparison using the
same benchmark engine, prompts and frozen histories. We changed only
`--prompt-cache-root`. Both settings used `--prompt-cache 6`. At 512,
the engine reused the 1,105-token engineering brief across threads.
The 410-token venue brief stayed below the threshold.

| Order | Threshold | Mean first token, ms | Total for 18 turns, s |
| --- | ---: | ---: | ---: |
| 1 | 2,048 | 417.2 | 15.690 |
| 2 | 512 | 359.2 | 14.653 |
| 3 | 512 | 359.1 | 14.653 |
| 4 | 2,048 | 413.3 | 15.636 |

All four runs generated the same 515 tokens, including the same two
booking issues. Both settings differed from the uncached run on three
answers. Mean first-token time fell from 415.23 to 359.17 ms (13.5%).
Mean completion time fell from 870.18 to 814.05 ms (6.5%).
Starting the first engineering chat cost about 77 ms more. Starting
the second took about 310 ms instead of 1,334 ms. The engine read 21
new tokens. The outgoing copy after the first engineering thread grew
from 834 to 984 MiB. Mean first-token time across the 13 within-thread
follow-ups changed from 200 to 193 ms.

Keep 2,048 as the default. Consider `--prompt-cache 6 --prompt-cache-root 512`
for workloads that repeatedly start new chats with the same long system
turn. One repeated engineering brief accounts for most of this result.
We did not test a representative spread of prompts between 512 and
1,104 tokens, concurrent users or live branching histories.

The local archive `build/format-lab/chat-trials.tar.xz` contains the
synthetic cases, request scripts, binary hashes, per-turn timings,
answers and token comparisons. Its SHA-256 is
`83b074f9003644be0bee2abb873af2b3ebe2d4bed137ffc8be1974bfc55fd1ce`.

## Mixed workloads on the packed reader

On 2026-12-23 we retested the [branching chat settings](verification.md#keeping-independent-conversations-in-host-ram)
on Linux with Qwen3.8 27B QUASAR NVFP4 at `59142f33c`. Each pass used
a fresh engine on one Quadro RTX 8000 at 250 W. We kept six checkpoints,
FP16 KV, a 4,096-token context, four-token MTP, one active slot, greedy
sampling, seed 42 and a limit of 128 new tokens. Times start at
submission of the token IDs and exclude model loading and warm-up.

Each pass ran the same 53 requests in order. A five-turn planning chat
was followed by eight independent requests with distinct system turns,
then eight questions sharing one 1,111-token system turn. We rotated
through four threads three times, then ten threads twice. These were
sequential requests. The engineering prompts used one synthetic release
table with different team identifiers at the start of each distinct
briefing. We froze the first baseline's answers in the input histories
and checked every prompt ID on replay.

The table gives mean milliseconds to first token. The last column
includes generation of all 53 replies. Each row averages two passes.
All explicit RAM budgets used oldest-first eviction. Without an explicit
budget the one-slot engine can still park one outgoing conversation.

| Root tokens | RAM / slots | One chat | Distinct | Shared | Four threads | Ten threads | All | Total seconds |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | No budget | 291.7 | 1,312 | 1,313 | 1,367 | 1,351 | 1,243 | 78.358 |
| 512 | No budget | 292.0 | 1,394 | 414 | 1,474 | 1,427 | 1,173 | 74.684 |
| 512 | 4 GiB / 8 | 292.2 | 1,398 | 424 | 680 | 1,445 | 1,002 | 65.596 |
| 2,048 | 4 GiB / 12 | 291.5 | 1,316 | 1,318 | 645 | 1,089 | 982 | 64.574 |
| 2,048 | 6 GiB / 12 | 291.8 | 1,315 | 1,315 | 636 | 811 | 875 | 58.856 |

The first three rows ran in order and then in reverse. The 512-token
threshold saved seven reads of the shared briefing. It also added about
80 ms to each independent request. Adding 4 GiB and eight slots saved
all eight return visits in the four-thread rotation. It saved none in
the ten-thread rotation. The earlier 56.9% first-token saving on
branching chats fell to 19.4% on this mix.

We then kept the 2,048-token threshold and tried 12 slots. With 4 GiB,
the engine reused five of the ten returning histories on each pass.
With 6 GiB it reused all ten. The largest parked size logged at a
restore rose from 3,690 to 5,726 MiB. These are snapshots of pinned
host memory. The engine may use more between restores.

We bracketed each 12-slot pair with baseline runs. Total times in
order were 78.536, 64.578, 64.571 and 78.447 seconds for 4 GiB, then
78.447, 58.809, 58.904 and 78.492 seconds for 6 GiB. The two comparisons
share the middle baseline. Against its adjacent baselines the 6 GiB
setting cut mean first-token time from 1,245 to 875 ms (29.8%) and
total time from 78.469 to 58.856 seconds (25.0%).

The first baseline generated 814 tokens. Both 512-token settings
changed four answers, including two requests with no reuse. The lower
threshold can split prefill at the system turn even on a miss, which
may explain those differences. With the original threshold both
12-slot settings changed just one answer. In that case both replies
said Worker-20 still needed review after its blocker cleared. Across
the five changed answers we found wording and formatting differences
and no change in facts or decisions. This check covers the synthetic
prompts above. It cannot establish general quality equivalence.

For frequent switching among similar threads with enough spare RAM,
the fastest setting was `--prompt-cache 6 --prompt-cache-root 2048`
with `--conversation-cache-mib 6144 --conversation-cache-slots 12`
and `--conversation-cache-eviction lru`. A single continuous chat saw
no measurable benefit. Keep the existing defaults for general use.

The local archive `build/format-lab/broad38.tar.xz` contains all 12
passes, the replay scripts, timing summaries and decoded differences.
Its SHA-256 is
`356ad478f9f31e58e4d728db920032bd22240e5e064faad183aab4f292ebc686`.

## Longer histories and varied tasks

On 2026-12-23 we kept the same build and hardware and compared the
6 GiB, 12-slot setting above with the default of no explicit RAM
budget. Both used the 2,048-token root threshold. Each replay ran in
ABBA order with a fresh engine and a warm-up before each pass. The
first baseline supplied the frozen histories. We checked every input
token and compared the generated IDs and stop reasons.

The longer replay used 66 requests with 2,061 to 3,225 input tokens.
Each thread had its own fictional register. Users corrected times,
venues and capacities, requested translations and asked for structured
output. We ran eight turns in one chat, seven rounds across four chats,
then three rounds across ten. Each row gives the mean time to first
token across the two passes and the count of returning requests that
reused a prefix per pass.

| Workload | Default, ms | 6 GiB, ms | Default hits | 6 GiB hits |
| --- | ---: | ---: | ---: | ---: |
| One chat | 510 | 510 | 7/7 | 7/7 |
| Four threads | 2,727 | 666 | 0/24 | 24/24 |
| Ten threads | 2,793 | 2,146 | 0/20 | 8/20 |
| All requests | 2,488 | 1,320 | 7/51 | 39/51 |

Total times in order were 190.128, 113.178, 113.202 and 190.461
seconds. The mean fell 40.5%. Across the two passes per setting,
median first-token time fell from 2,723 to 397 ms. The 95th percentile
fell from 3,213 to 3,010 ms. The largest parked size logged at a
restore was 5,473 MiB. Twelve slots do not guarantee that ten long
histories will fit.

Every pass reproduced all 1,855 output tokens. Thirty checks found
the expected corrected fields in the replies. Some free-text replies
still contained errors. For example, both settings repeated an old
venue alongside its replacement in a Spanish translation.

The second replay rotated through SQL review, fiction editing, event
planning and release handovers for six rounds. Input lengths ranged
from 139 to 1,478 tokens. The default reused no prefixes. With 6 GiB
the engine reused all 20 returning histories. Mean first-token time
fell from 963 to 379 ms. The 95th percentile fell from 1,601 to 923 ms.
Total times in order were 42.201, 28.106, 28.082 and 42.256 seconds.

Both settings generated 1,195 tokens per pass. Each reproduced its
own replies exactly. Between settings, 20 of 24 replies matched.
One release handover rephrased the same decisions. The booking JSON
differed by a newline. A story summary and its Spanish translation
changed a time reference. The original story specified ten past two.
The baseline summary said midnight and the cached summary said night.
That avoided the incorrect hour but lost the precise time. The frozen
history meant both translations received the baseline summary.

The 6 GiB setting helped most when several conversations fit in RAM.
Keep it optional. These sequential replays do not measure simultaneous
requests, live user reactions or memory pressure in a running service.

The local archive `build/format-lab/chat38.tar.xz` contains both
workloads, the engine checksum, timings, token IDs and comparisons.
Its SHA-256 is
`4a042ea4a1c98f948b8f4c5cc21ea4959f97dfc708b0c88780852b76ed582dc1`.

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

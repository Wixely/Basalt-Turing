# When to try a third draft again

Measured 2026-12-12. Review 2026-12-19. Owner agent.

We kept the four-window rule in `6ab1f3a36`. It improved throughput
by **5.08% when prose turned into a list** and **1.79% overall**.
The effect on the other groups was below 0.2% in either direction.
It applies to a single active greedy slot on Turing with `--spec 4`.
The live two-draft service was unchanged.

The [paired projection tests](turing-paired-projections.md) showed why
draft depth matters when a model starts a list after writing prose.
Early rejections can keep cumulative acceptance below 80% even after
the answer becomes predictable. The previous rule then requested two
drafts, with another chance at a third every 16 windows.

We tested an earlier retry after consecutive windows in which the model
accepted every neural draft. Each window must contain at least two
drafts. A rejection, a shorter window, a suffix lookup or a grammar
adjustment breaks the streak. The retry lets the engine generate a
third draft. The confidence policy still decides how many to verify.

## Two-window screen

The first experiment used ten requests. The four from the previous
depth comparison were followed by six new prompts. We saw runs of
two or three fully accepted windows in ordinary conversation, where
the extra work could cost more than it saved.

| Tokens/s | Baseline A1 | Two B1 | Two B2 | Baseline A2 | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured | 75.04 | 73.66 | 73.55 | 74.54 | −1.58% |
| Conversation | 52.87 | 52.31 | 52.28 | 52.68 | −0.91% |
| Prose to list | 61.07 | 63.78 | 63.70 | 60.78 | +4.63% |
| List to prose | 62.88 | 62.72 | 62.64 | 62.59 | −0.09% |
| Combined | 60.75 | 61.50 | 61.43 | 60.47 | +1.41% |

## Four-window check

We chose four after inspecting the first ten prompts. We added two
conversations, one prose-to-list prompt and one list-to-prose prompt
to check that choice on unseen requests. Compare each variant with
its own baseline because the prompt mix changed.

| Tokens/s in run order | Four B1 | Baseline A1 | Baseline A2 | Four B2 | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured | 74.27 | 74.48 | 74.51 | 74.43 | −0.19% |
| Conversation | 52.21 | 52.17 | 52.19 | 52.07 | −0.08% |
| Prose to list | 64.80 | 61.55 | 61.59 | 64.59 | +5.08% |
| List to prose | 64.20 | 64.08 | 64.09 | 64.05 | +0.07% |
| Combined | 61.71 | 60.54 | 60.56 | 61.55 | +1.79% |

Both passes through the four prose-to-list prompts took 182 verification
windows with recovery and 200 with the baseline. Every other prompt used
the same window count in both builds. Over 2,916 timed tokens per build,
decode time fell from 48.160 to 47.313 seconds. On just the four added
prompts throughput rose 1.10%, from 60.86 to 61.53 tokens/s.

The new conversations cover database queries, gardening, baking and
library design. The six new format changes cover odd numbers,
subtraction, clock times, shopping estimates, even numbers and place
value. The lists are deliberately regular. Results may differ for
less predictable output such as JSON records containing free text.

## Method

Both experiments used the Quadro RTX 8000 48 GB at 250 W on Linux,
Qwen3.8-27B QUASAR NVFP4, GPU-resident dense matrices, host embeddings
and no experts. Each fresh process used the native client with
`--spec 4 --max-context 4096 --kv fp16 --max-running 1 --prompt-cache 0`,
temperature zero, seed 42 and window logging on. A structured warm-up
preceded each run. Input IDs and order were fixed across variants.

Structured and conversational requests generated 64 tokens. The first
two format changes used 160 tokens each. The new format changes used
128 each. We checked the decoded text to confirm the switches in both
directions. The limits can cut a list or paragraph short. We measure
token agreement and decode time here, with no score for answer quality.
Rates divide all tokens after the first in each group by their summed
decode seconds. Changes pool the two runs per build.

All 96 timed requests matched their baseline token IDs and showed zero
prompt reuse. All four CPU header test groups passed. The
[code and mixed JSON check](turing-nvfp4-code-json.md#did-earlier-draft-recovery-help-these-prompts)
found a small slowdown on SQL despite higher draft acceptance.

The baseline was `366a3f1ba`. The two-window variant was an isolated
test build. The private archive includes its patch, the four-window
patch, native clients, prompts, token IDs, window logs and timings.

- Baseline executable SHA-256 `b4d9cdb3f079586299ad3056a1f7c7fe13525882c317a413cac668d49576ed1b`
- Two-window executable SHA-256 `e3f1a21c782b5d8077d51335df55ec3b37371f1dfcbf378db4ac9a9604146147`
- Four-window executable SHA-256 `8c823ae9c3db024b5b8f544e30e60eb07e88ebbd859a2949e99648de40ae63d4`
- Archive SHA-256 `71f7820371446e539e91b9cce489af5dafc02c0c072bf391a193fd90eabe0a15`

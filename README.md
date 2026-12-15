---
title: Quarry
emoji: 🧊
colorFrom: gray
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
hf_oauth: true
hf_oauth_expiration_minutes: 480
short_description: Claude Opus 5.5 agent for the HF Agents Course GAIA final
---

# quarry

An agent for the final assignment of the Hugging Face [Agents Course](https://huggingface.co/learn/agents-course) (Unit 4). The course hands out 20 questions from GAIA Level 1, the kind where you have to read an old Wikipedia revision, sum a spreadsheet column, listen to a voice memo or find the best move in a chess position before you can answer, and it scores them by exact match. Quarry answers them with Claude Opus 5.5. The code runs in a public Hugging Face Space, and the same code runs on my computer.

**Result:** 20 out of 20 on the official run, for $1.30 in API calls. On 15 GAIA validation questions from outside the course's 20 it got all 15 right in its latest run, for $0.56.

## How it works

There's no agent framework. It's a single loop over the Anthropic Messages API that keeps Claude's thinking and the server-side tool blocks in the conversation exactly as they came back. I expected a framework to flatten those and cost the model its train of thought. Later I built a smolagents version to check, and it did [about as well](#compared-with-smolagents).

Claude gets web search, web fetch and code execution as server tools. Three things run on the Space itself because the hosted tools don't cover them. Stockfish (through python-chess) handles chess positions. For YouTube, it can read a video's transcript or look at frames taken from it. And since the hosted fetch tool only opens links it has already seen, a small `open_url` tool opens the addresses Claude works out itself, such as an API query or an old Wikipedia revision.

Attachments get sorted out before the model sees the question. The course API lists five of them but returned 404 for every one when I tried, so the agent falls back to the same files in the GAIA dataset on Hugging Face. It downloads the attachment and nothing else; the metadata with the answers stays where it is. Images go in as images. Audio is transcribed with faster-whisper, and spreadsheets or Python files land in the code execution container, where Claude can open them with pandas or simply run them.

Four questions run at a time. Each answer has to end with a `FINAL ANSWER:` line (the convention GAIA itself uses), and a small normalizer strips trailing periods and stray prefixes before anything is submitted.

While a run is going, the Space shows which questions are done and, for each one, the tools it called and what it cost.

## Rules I'm holding myself to

- No answers in the code: no branching on task IDs or question text, no answer cache in the repo.
- The agent can't search or open Hugging Face sites, which is where the GAIA dataset and other people's submissions live.
- I tune against GAIA validation questions outside the course's 20 and only make general fixes, like a formatting rule or better tool error handling. Nothing aimed at a single question.
- I made the official run once, from my computer, with `scripts/official_run.py`. I wanted to make it from the Space, but YouTube asks the Space to prove it isn't a bot, so the agent can't watch videos there. The script solves every question from scratch and sends whatever comes out. No other script calls `/submit`.

## Who can press Run

The Space runs on my Anthropic key, so the server checks the signed-in Hugging Face username and turns away anyone who isn't me before a single API call goes out. Visitors see the official run instead: how long each question took, which tools it called and when, but not the questions or the answers. The Showcase tab has full traces of three demo questions (none of them from GAIA). To run it on your own key, duplicate the Space, add `ANTHROPIC_API_KEY` as a secret and set `QUARRY_OWNER` to your username. The attachments also need an `HF_TOKEN` secret from an account that has accepted the [GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA) terms.

## Results

| | Correct | Cost | Time |
|---|---|---|---|
| Official run, the course's 20 questions | 20 of 20 | $1.30 | 4 min |
| GAIA validation, 15 other questions | 15 of 15 | $0.56 | 3 min |

Before the official run I had tested the agent on the same 20 questions: one full run and a few partial ones, none of them submitted or scored. The validation questions are the better guide to how it does on something new. I have run those four times, and it got 14, 14, 15 and 15 right. The miss was the same question both times.

## Compared with smolagents

`quarry_smol` is the same agent built as a smolagents `CodeAgent`. It has the same model, effort setting and answer rules, and my own tools are wrapped for it. For web search and reading pages it uses the framework's tools, where quarry uses Claude's. These are the latest runs of each on the same 15 validation questions:

| | Correct | Cost | Median time | Slowest question |
|---|---|---|---|---|
| quarry | 15 of 15 | $0.56 | 9 s | 159 s |
| smolagents | 13 of 15 | $0.70 | 7 s | 220 s |

Counting every full run, quarry has 58 of 60 right and smolagents 27 of 30. With only 15 different questions that's too close to call. One question accounts for four of the five misses: both agents get it wrong, always with the same answer, and quarry got it right twice. The other miss was smolagents leaving one item out of a long list it read from an image, which it had read correctly the run before.

Cost is close too. Most of the gap comes from a single question that sends both agents digging through the Internet Archive. Leave that one out and it's $0.49 for quarry and $0.44 for smolagents. Quarry's total includes $0.04 for Claude's web searches, while smolagents searches DuckDuckGo for free.

smolagents does drop Claude's thinking between steps and keeps only the text, but on these questions I couldn't see that it hurt. The effort setting gets through. A tool can't show the model an image, though, so video frames need a callback that attaches them to the step. Neither chess nor video frames came up in these 15 questions, so the result says nothing about those.

The bigger difference is where code runs. Quarry's runs in Anthropic's container. smolagents runs it on my computer by default, and a library like pandas would let that code open any file or website, including the ones I block. So the smolagents version can't import it. My code reads the attachment first and hands over the text.

The comparison also turned up a mistake in quarry. It wrote its instructions and tool list to the prompt cache again for every question instead of reading them back. Fixing that took the same 15 questions from $1.05 to $0.56. The official run was made before the fix.

To repeat it on your own key: `uv run python scripts/compare.py --n 15`. It never submits anything.

## License

[MIT](LICENSE)

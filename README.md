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

**Status:** the agent and the Space app work, but the official run hasn't happened yet, so there's no score. On 15 GAIA validation questions from outside the course's 20 it got 14 right, for $0.96 in API calls.

## How it works

There's no agent framework. It's a single loop over the Anthropic Messages API that keeps Claude's thinking and the server-side tool blocks in the conversation exactly as they came back, because frameworks tend to flatten those and the model then loses track of what it already tried.

Claude gets web search, web fetch and code execution as server tools. Three things run on the Space itself because the hosted tools don't cover them. Stockfish (through python-chess) handles chess positions. For YouTube, it can read a video's transcript or look at frames taken from it. And since the hosted fetch tool only opens links it has already seen, a small `open_url` tool opens the addresses Claude works out itself, such as an API query or an old Wikipedia revision.

Attachments get sorted out before the model sees the question. The course API lists five of them but returned 404 for every one when I tried, so the agent falls back to the same files in the GAIA dataset on Hugging Face. It downloads the attachment and nothing else; the metadata with the answers stays where it is. Images go in as images. Audio is transcribed with faster-whisper, and spreadsheets or Python files land in the code execution container, where Claude can open them with pandas or simply run them.

Four questions run at a time. Each answer has to end with a `FINAL ANSWER:` line (the convention GAIA itself uses), and a small normalizer strips trailing periods and stray prefixes before anything is submitted.

While a run is going, the Space shows which questions are done and, for each one, the tools it called and what it cost.

## Rules I'm holding myself to

- No answers in the code: no branching on task IDs or question text, no answer cache in the repo.
- The agent can't search or open Hugging Face sites, which is where the GAIA dataset and other people's submissions live.
- I tune against GAIA validation questions outside the course's 20 and only make general fixes, like a formatting rule or better tool error handling. Nothing aimed at a single question.
- The official run is made once, from my computer, with `scripts/official_run.py`. I wanted to make it from the Space, but YouTube asks the Space to prove it isn't a bot, so the agent can't watch videos there. The script solves every question from scratch and sends whatever comes out. No other script calls `/submit`.

## Who can press Run

The Space runs on my Anthropic key, so the server checks the signed-in Hugging Face username and turns away anyone who isn't me before a single API call goes out. Visitors get a Showcase tab instead, with recorded traces of three demo questions (none of them from GAIA). To run it on your own key, duplicate the Space, add `ANTHROPIC_API_KEY` as a secret and set `QUARRY_OWNER` to your username. The attachments also need an `HF_TOKEN` secret from an account that has accepted the [GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA) terms.

## Results

Nothing yet. After the official run this section gets the score, the total cost and the wall-clock time, next to a smolagents version that uses the same tools on the same dev questions, so the comparison is measured rather than guessed.

## License

[MIT](LICENSE)

# quarry

An agent for the final assignment of the Hugging Face [Agents Course](https://huggingface.co/learn/agents-course) (Unit 4). The course hands out 20 questions from GAIA Level 1, the kind where you have to read an old Wikipedia revision, sum a spreadsheet column, listen to a voice memo or find the best move in a chess position before you can answer, and it scores them by exact match. Quarry answers them with Claude Opus 5.5 and submits from a public Hugging Face Space.

**Status:** being built. There's no code here yet and no score; the numbers further down will appear once the agent has actually run, and not before.

## How it's going to work

There's no agent framework. It's a single loop over the Anthropic Messages API that keeps Claude's thinking and the server-side tool blocks in the conversation exactly as they came back, because frameworks tend to flatten those and the model then loses track of what it already tried.

Claude gets web search, web fetch and code execution as server tools. Two things run on the Space itself since no hosted tool covers them: Stockfish (through python-chess) for chess positions, and a YouTube transcript fetcher.

Attachments get sorted out before the model sees the question. Images go in as images. Audio is transcribed with faster-whisper, and spreadsheets or Python files land in the code execution container, where Claude can open them with pandas or simply run them.

Four questions run at a time. Each answer has to end with a `FINAL ANSWER:` line (the convention GAIA itself uses), and a small normalizer strips trailing periods and stray prefixes before anything is submitted.

While a run is going, the Space shows which questions are done and, for each one, the tools it called and what it cost.

## Rules I'm holding myself to

- No answers in the code: no branching on task IDs or question text, no answer cache in the repo.
- The agent can't search huggingface.co, which is where the GAIA dataset and other people's submissions live.
- I tune against GAIA validation questions outside the course's 20 and only make general fixes, like a formatting rule or better tool error handling. Nothing aimed at a single question.
- The official submission happens only from the Space; local scripts never call `/submit`.

## Who can press Run

The Space will run on my Anthropic key, so the server checks the signed-in Hugging Face username and turns away anyone who isn't me before a single API call goes out. Visitors get a Showcase tab instead, with recorded traces of a few demo questions I wrote myself (none of them from GAIA). To run it on your own key, duplicate the Space, add `ANTHROPIC_API_KEY` as a secret and set `QUARRY_OWNER` to your username.

## Results

Nothing yet. After the official run this section gets the score, the total cost and the wall-clock time, next to a smolagents version that uses the same tools on the same dev questions, so the comparison is measured rather than guessed.

## License

[MIT](LICENSE)

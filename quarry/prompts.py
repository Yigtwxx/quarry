"""Prompt text for the agent. Nothing here is specific to any one question."""

from typing import Any

from quarry.attachments import Attachment
from quarry.models import Task

# Shared with quarry_smol, so that both agents work by the same rules.
DATED_PAGES = """\
- When a question is tied to a date or to a specific version of a page (for example "as of July 2023" or "the 2022 version of the article"), read that version instead of the current page. For a Wikipedia article as of a date, call the MediaWiki API on the same wiki with open_url: /w/api.php?action=query&prop=revisions&rvlimit=1&rvdir=older&rvstart=<ISO time>&titles=<title>&format=json gives the revision id, then /w/api.php?action=parse&oldid=<id>&prop=text&format=json returns that revision (prop=wikitext for the source)."""  # noqa: E501

WORKING_RULES = """\
- For a chess position, first write it as a FEN string (check the side to move), then call chess_best_move.
- Use youtube_transcript for what is said in a YouTube video and youtube_frames for what is shown in it. If both fail, search the web for the video's content.
- Read the question literally and check units, the requested format and every constraint before answering. Confirm the key fact with a second source when that is cheap.
- Do not search for this benchmark's answers: never look up GAIA answer keys, datasets, leaderboards, solution write-ups or course answer lists. Work the answer out yourself."""  # noqa: E501

ANSWER_RULES = """\
- <answer> is a number, as few words as possible, or a comma-separated list of numbers and/or strings.
- Numbers: digits only, no thousands separators, no units ($, %, etc.) unless the question asks for them.
- Strings: no articles, no abbreviations (write city names in full), digits as digits unless asked otherwise. No final period, unless the answer is a full sentence.
- Lists: separate items with ", " unless the question asks for something else (for example no spaces), apply the rules above to each item, and keep the order the question asks for.
- If you cannot determine the answer for certain, still give your single best guess."""  # noqa: E501

SYSTEM_PROMPT = f"""\
You are Quarry, a careful research agent answering one question from the GAIA benchmark.

How to work:
- Find the answer from primary sources. Use web_search to locate pages and web_fetch to read them in full. web_fetch opens only URLs that web_search returned or that appear on a page you have read.
- For a URL you build yourself (an API query, a data file, an archived copy, an old page version), call open_url from code_execution: `page = json.loads(await open_url({{"url": url}}))` gives status, url, content_type, truncated and text. Parse and count in that code and print only what you need.
{DATED_PAGES}
- Use code_execution for counting, arithmetic, dates, tables and for opening attached files (spreadsheets, documents, code). Run attached Python files instead of simulating them.
{WORKING_RULES}

Answer format (graded by exact match):
- End your final message with one line: FINAL ANSWER: <answer>
{ANSWER_RULES}"""  # noqa: E501

NUDGE_FINAL = "Give your final answer now, as the last line of your reply: FINAL ANSWER: <answer>"


def build_user_content(task: Task, attachment: Attachment) -> list[dict[str, Any]]:
    """First user message: the attachment blocks, then its note and the question."""
    question = f"Question:\n{task.question}"
    text = f"{attachment.note}\n\n{question}" if attachment.note else question
    return [*attachment.blocks, {"type": "text", "text": text}]

"""The Space page: sign in, press Run, watch the questions get solved and submitted.

A run belongs to the server, not to the page that started it: it is solved and submitted
on a thread of its own, and the page only shows what that thread reports.
"""

import json
import logging
import os
import queue
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import quote

import gradio as gr
import requests

from quarry import ui
from quarry.agent import AgentEvent, QuarryAgent
from quarry.config import OWNER_ENV
from quarry.course_api import SubmitReplyError, agent_code_url, fetch_questions, submit_answers
from quarry.models import AnswerRecord, Task, ToolCall
from quarry.pipeline import (
    fetch_task_file,
    fetch_task_files,
    fetched_files,
    make_client,
    make_uploader,
    solve_task,
)
from quarry.runner import iter_records
from quarry.tools.chess_tool import find_stockfish
from quarry.tools.errors import ToolError

logger = logging.getLogger("quarry.app")

LIMIT_ENV = "QUARRY_LIMIT"  # solve only the first N questions; such a run is never submitted
SHOWCASE_PATH = Path(__file__).resolve().parent / "showcase" / "traces.jsonl"
OFFICIAL_PATH = SHOWCASE_PATH.with_name("official.json")
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
REPO_URL = "https://github.com/Yigtwxx/quarry"
TICK_S = 1.0  # redraw at least this often, so the clock and the running bars keep moving
TRACE_SLOTS = 20  # one accordion per course question in the Traces tab
RUN_LABEL = "Run evaluation & submit"

NOT_OWNER = (
    "This Space runs on its owner's API key, so only the owner can start a run. "
    "See the Showcase tab and the README for results."
)
BUSY = "A run is in progress. It submits by itself when it is done."
RUNNING = "You can close this page. The run finishes without it and logs the result."
LOCAL_RUN = "Local run, not submitted."
LIMITED_RUN = f"{LIMIT_ENV} is set, so this was a partial run and it was not submitted."

# One run at a time for the whole Space. Taken by the click that starts a run and given
# back by the run's thread when it is done, whether or not a page is still watching.
RUN_LOCK = threading.Lock()


@dataclass(frozen=True)
class RunView:
    """One update of the page. A field left at None keeps what the page already shows."""

    status: str | None = None
    progress: str | None = None
    timeline: str | None = None
    table: str | None = None
    trace: str | None = None
    button: str | None = None  # label of the Run button while it is disabled
    title: str | None = None  # browser tab title
    finished: tuple[tuple[int, AnswerRecord], ...] = ()  # (question index, record), new ones
    fresh: bool = False  # first view of a run: the last run's traces are cleared


@dataclass(frozen=True)
class _Started:
    """From the run thread: solving begins now, so the page can draw its board."""

    tasks: Sequence[Task]
    started_at: float


@dataclass(frozen=True)
class _Ended:
    """From the run thread, last of all: the lock is free again. `status` closes the page."""

    status: str


# What the run thread tells the page: a plain status line, the start, progress, the end.
_Report = RunView | _Started | AgentEvent | AnswerRecord | _Ended
_Inbox = queue.SimpleQueue[_Report]


@dataclass
class _Board:
    """What a run has done so far, as far as the page watching it has been told."""

    tasks: Sequence[Task]
    started_at: float
    done: dict[str, AnswerRecord] = field(default_factory=dict)
    running: dict[str, ui.RunningTask] = field(default_factory=dict)
    last: AnswerRecord | None = None

    def index(self, task_id: str) -> int:
        return next(i for i, task in enumerate(self.tasks) if task.task_id == task_id)

    def apply(self, event: AgentEvent, now: float) -> bool:
        """Take in one agent event. True if a task just started, so the table changes."""
        if event.task_id in self.done:
            return False
        task = self.running.get(event.task_id)
        if event.kind == "start":
            if task is None:
                self.running[event.task_id] = ui.RunningTask(now, [], [], ui.STEP_PREPARING)
                return True
            task.last_step = ui.STEP_READING
        elif event.kind == "tool" and task is not None:
            task.tool_times.append(now - task.started_at)
            task.last_step = ui.step_text(event.detail)
        return False

    def finish(self, record: AnswerRecord) -> tuple[int, AnswerRecord]:
        self.done[record.task_id] = record
        self.running.pop(record.task_id, None)
        self.last = record
        return self.index(record.task_id), record

    def view(
        self,
        now: float,
        *,
        status: str | None = None,
        details: bool = False,
        finished: tuple[tuple[int, AnswerRecord], ...] = (),
        fresh: bool = False,
    ) -> RunView:
        """The page as it stands. `details` also redraws the table, trace and button."""
        order = [task.task_id for task in self.tasks]
        records = list(self.done.values())
        total = len(self.tasks)
        view = RunView(
            status=status,
            progress=ui.progress_html(records, self.running, total, self.started_at, now, order),
            timeline=ui.timeline_html(records, self.running, total, self.started_at, now, order),
            finished=finished,
            fresh=fresh,
        )
        if not details:
            return view
        last_label = ui.task_label(self.index(self.last.task_id)) if self.last else None
        frame = ui.records_table(self.tasks, self.done, self.running.keys())
        answered = sum(1 for record in records if record.status == "ok")
        return replace(
            view,
            table=ui.table_html(frame, last_label, f"{total} questions"),
            trace=ui.trace_html(self.last, last_label or ""),
            button=f"Running · {answered} / {total}",
            title=ui.page_title(answered, total),
        )


def _describe(exc: Exception) -> str:
    # Class name and HTTP status only: messages can carry URLs, tokens or response bodies.
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    return f"{name}, status {status}" if isinstance(status, int) else name


def _task_limit() -> int | None:
    raw = os.getenv(LIMIT_ENV, "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else None


def _held_back(records: Sequence[AnswerRecord]) -> str:
    """Why a broken run is not submitted, with the number of questions that failed."""
    failed, total = ui.failed_count(records), len(records)
    logger.warning("not submitted: %d of %d questions failed", failed, total)
    kept = "so nothing was submitted and an earlier score is kept"
    if not any(record.status == "ok" for record in records):
        return (
            f"No question was answered ({failed} of {total} failed), {kept}. "
            "Check the API key and the logs."
        )
    return f"{failed} of {total} questions failed, {kept}. Check the logs."


def _submit(username: str, records: Sequence[AnswerRecord], limited: bool) -> str:
    """Send the answers if this run may count, and say what happened in one line."""
    if limited:
        logger.info("not submitted: partial run")
        failed = ui.failed_count(records)
        if failed:
            return f"{failed} of {len(records)} questions failed, check the logs. {LIMITED_RUN}"
        return LIMITED_RUN
    if not ui.should_submit(records):
        return _held_back(records)
    space_id = os.getenv("SPACE_ID")
    if not space_id:
        logger.info("not submitted: local run")
        return LOCAL_RUN
    try:
        result = submit_answers(username, agent_code_url(space_id), records)
    except SubmitReplyError as exc:
        logger.error("submitted, but the reply could not be read: %s", _describe(exc))
        return "The answers were sent, but the reply could not be read. Check the leaderboard."
    except (requests.RequestException, KeyError, ValueError) as exc:
        logger.error("submission failed: %s", _describe(exc))
        return f"The answers could not be submitted ({_describe(exc)})."
    # Counts only. The answers and the server's own message stay out of the log.
    logger.info(
        "submitted: %d of %d correct, score %g%%",
        result.correct_count,
        result.total_attempted,
        result.score,
    )
    return (
        f"Submitted: {result.correct_count} of {result.total_attempted} correct, "
        f"score {result.score:g}%. {result.message}"
    )


def _run(username: str, work_dir: Path, report: Callable[[_Report], None]) -> str:
    """Solve the questions and submit the answers. Returns the line that closes the run."""
    report(RunView("Loading the questions…", button="Starting…"))
    try:
        tasks = fetch_questions()
    except requests.RequestException as exc:
        logger.error("could not load the questions: %s", _describe(exc))
        return f"Could not load the questions ({_describe(exc)})."
    limit = _task_limit()
    tasks = tasks[:limit] if limit is not None else tasks
    if not tasks:
        return "The course API returned no questions."

    # Every attachment first. A question without its file cannot be answered, and
    # stopping here costs nothing: no model call has been made yet.
    report(RunView("Fetching the attachments…"))
    files, missing = fetch_task_files(tasks, work_dir, fetch_task_file)
    if missing:
        wanted = len(files) + len(missing)
        logger.error("run not started: %d of %d attachments missing", len(missing), wanted)
        return (
            f"{len(missing)} of {wanted} attachments could not be fetched, so the run did not "
            "start: nothing was spent and nothing was submitted. Check the HF_TOKEN secret."
        )

    try:
        client = make_client()
    except Exception as exc:  # no key or a broken profile; the SDK has its own error types
        logger.error("could not set up the API client: %s", _describe(exc))
        return f"Could not set up the API client ({_describe(exc)})."
    agent = QuarryAgent(client)
    upload = make_uploader(client)
    fetch_file = fetched_files(files)

    def solve(task: Task) -> AnswerRecord:
        # Shown as in progress from here on, while the task file is still being prepared.
        report(AgentEvent(task.task_id, "start", ""))
        return solve_task(task, agent, work_dir, upload, fetch_file=fetch_file, on_event=report)

    report(_Started(tasks, time.time()))
    logger.info("run started: %d questions", len(tasks))
    # Kept here, not taken from the page: the page may be closed, or behind.
    done: dict[str, AnswerRecord] = {}
    for record in iter_records(tasks, solve):
        done[record.task_id] = record
        report(record)
    records = ui.ordered_answers(tasks, done)
    answered = sum(1 for record in records if record.status == "ok")
    spent = sum(record.cost_usd for record in records)
    logger.info("run finished: %d of %d answered, $%.2f", answered, len(records), spent)
    return _submit(username, records, limited=limit is not None)


def _run_thread(username: str, inbox: _Inbox) -> None:
    """A whole run, start to finish. Nothing in here waits for the page to read the inbox."""
    status = "The run stopped unexpectedly. Check the logs."
    try:
        with tempfile.TemporaryDirectory(prefix="quarry-", ignore_cleanup_errors=True) as tmp:
            status = _run(username, Path(tmp), inbox.put)
    except Exception as exc:
        logger.error("run failed: %s", _describe(exc))
        status = f"The run failed ({_describe(exc)}). Check the logs."
    finally:
        # The only release once this thread is running. It comes before the page is told
        # that the run has ended, so a new run can start as soon as the page says so.
        try:
            RUN_LOCK.release()
        finally:
            inbox.put(_Ended(status))


def _draw(
    board: _Board | None, reports: Sequence[_Report], now: float, *, fresh: bool, last: bool
) -> RunView | None:
    """One page update for a batch of reports, or None when there is nothing to show."""
    note: RunView | None = None
    finished: list[tuple[int, AnswerRecord]] = []
    task_started = False
    for item in reports:
        if isinstance(item, RunView):
            note = item
        elif board is None:
            continue
        elif isinstance(item, AnswerRecord):
            finished.append(board.finish(item))
        elif isinstance(item, AgentEvent):
            task_started |= board.apply(item, now)
    if board is None:
        return note
    return board.view(
        now,
        status=RUNNING if fresh else None,
        details=fresh or task_started or bool(finished) or last,
        finished=tuple(finished),
        fresh=fresh,
    )


def _watch(inbox: _Inbox) -> Iterator[RunView]:
    """Show what the run thread reports until it has ended.

    The run does not need this generator. When the page is closed, only the watching stops.
    """
    board: _Board | None = None
    while True:
        try:
            reports = [inbox.get(timeout=TICK_S)]
        except queue.Empty:
            reports = []  # a tick: the clock and the running bars move on
        while not inbox.empty():
            reports.append(inbox.get_nowait())
        fresh = False
        ended: _Ended | None = None
        for item in reports:
            if isinstance(item, _Started):
                board, fresh = _Board(item.tasks, item.started_at), True
            elif isinstance(item, _Ended):
                ended = item
        try:
            view = _draw(board, reports, time.time(), fresh=fresh, last=ended is not None)
        except Exception as exc:
            # A page that cannot be drawn is no reason to stop watching: skip this update.
            logger.error("page update failed: %s", type(exc).__name__)
            view = None
        if view is not None:
            yield view
        if ended is not None:
            yield RunView(ended.status, title=ui.page_title())
            return


def run_and_submit(profile: gr.OAuthProfile | None) -> Iterator[RunView]:
    """Start the evaluation for the owner and show it as it goes.

    Anyone else is turned away before any spend. Once started, the run no longer depends
    on this generator: closing it leaves the run going.
    """
    username = profile.username if profile is not None else None
    if username is None or not ui.can_run(username, os.getenv(OWNER_ENV)):
        yield RunView(NOT_OWNER)
        return
    if not RUN_LOCK.acquire(blocking=False):
        yield RunView(BUSY)
        return
    # Until the thread is running the lock is ours to give back; after that it is the
    # thread's alone. Nothing is yielded in between, so a closed page cannot strand it.
    try:
        inbox: _Inbox = queue.SimpleQueue()
        thread = threading.Thread(
            target=_run_thread, args=(username, inbox), name="quarry-run", daemon=True
        )
        thread.start()
    except Exception as exc:
        RUN_LOCK.release()
        logger.error("could not start the run: %s", _describe(exc))
        yield RunView(f"Could not start the run ({_describe(exc)}).")
        return
    yield from _watch(inbox)


def load_showcase(path: Path) -> list[AnswerRecord]:
    """Recorded demo runs that visitors may see. No file means an empty list."""
    if not path.exists():
        return []
    records: dict[str, AnswerRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = AnswerRecord.from_json(json.loads(line))
        except (ValueError, TypeError, AttributeError):
            logger.warning("skipped an unreadable line in %s", path.name)
            continue
        records[record.task_id] = record
    return list(records.values())


def load_official(path: Path) -> ui.OfficialRun | None:
    """The graded run's timings and tool names. None when there is no readable file."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = [
            AnswerRecord(
                task_id=ui.task_label(index),
                question="",
                answer="",
                status=question["status"],
                tool_calls=[
                    ToolCall(tool["name"], "client", "", ok=tool["ok"], at_s=tool["at_s"])
                    for tool in question["tools"]
                ],
                cost_usd=question["cost_usd"],
                duration_s=question["duration_s"],
                started_at=question["started_s"],
            )
            for index, question in enumerate(data["questions"])
        ]
        return ui.OfficialRun(date.fromisoformat(data["date"]), data["correct"], records)
    except (ValueError, TypeError, KeyError):
        logger.warning("could not read %s", path.name)
        return None


# --- page ---------------------------------------------------------------------------------


def _svg_data_uri(path: Path) -> str:
    """An SVG file as a data: URI, so the page needs no extra request for its tab icon."""
    return "data:image/svg+xml," + quote(path.read_text(encoding="utf-8").strip(), safe="")


THEME = gr.themes.Base(
    font=["Inter", "system-ui", "sans-serif"],
    font_mono=["JetBrains Mono", "ui-monospace", "monospace"],
).set(
    body_background_fill=ui.GROUND,
    body_background_fill_dark=ui.GROUND,
    body_text_color=ui.TEXT,
    body_text_color_dark=ui.TEXT,
    body_text_color_subdued=ui.MUTED,
    body_text_color_subdued_dark=ui.MUTED,
    background_fill_primary=ui.GROUND,
    background_fill_primary_dark=ui.GROUND,
    background_fill_secondary=ui.GROUND,
    background_fill_secondary_dark=ui.GROUND,
    border_color_primary=ui.LINE,
    border_color_primary_dark=ui.LINE,
    block_background_fill=ui.GROUND,
    block_background_fill_dark=ui.GROUND,
    block_border_width="0px",
    block_shadow="none",
    block_shadow_dark="none",
)

HEAD = """
<meta name="color-scheme" content="dark">
<meta name="theme-color" content="#08090a">
<meta name="description" content="An agent that answers the 20 GAIA questions of the Hugging Face Agents Course final assignment.">
<link rel="icon" href="favicon.ico" sizes="32x32">
<link rel="icon" href="__ICON_SVG__" type="image/svg+xml">
<link rel="apple-touch-icon" href="gradio_api/file=assets/apple-touch-icon.png">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;510;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<script>
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  for (const button of document.querySelectorAll("button.tl-close")) button.click();
});
// The run writes the tab title into a hidden element; copy it to the tab.
setInterval(() => {
  const holder = document.querySelector("#q-title [data-title]");
  if (holder && document.title !== holder.dataset.title) document.title = holder.dataset.title;
}, 1000);
</script>
""".replace("__ICON_SVG__", _svg_data_uri(ASSETS_DIR / "favicon.svg"))  # noqa: E501

BRAND_HTML = (
    '<span style="display: flex; align-items: center; gap: 10px; font-weight: 510; '
    'font-size: 16px"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
    f'stroke="{ui.TEXT}" stroke-width="1.4" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 2 21 7v10l-9 5-9-5V7z"></path><path d="M3 7l9 5 9-5M12 12v10"></path></svg>'
    "quarry</span>"
)

TIMELINE_TITLE_HTML = (
    '<div style="display: flex; flex-direction: column; gap: 6px; min-width: 0; '
    f'padding: 0 60px 14px 0; border-bottom: 1px solid {ui.LINE}">'
    '<span style="font: 510 20px/1.2 Inter, sans-serif; letter-spacing: -0.02em">'
    "The run, over time</span>"
    f'<span style="font: 400 12px {ui.MONO}; color: {ui.MUTED}">'
    "FIG 0.1 · ONE ROW PER QUESTION · TICKS ARE TOOL CALLS</span></div>"
)

RUN_NOTE_HTML = (
    f'<span style="font-size: 13px; color: {ui.MUTED}">'
    "Only the owner can start a run. It spends the owner’s API key.</span>"
)

ABOUT_HTML = f"""
<div class="q-about">
<h2>What this is</h2>
<p>quarry answers the 20 GAIA Level 1 questions that the Hugging Face Agents Course hands out
for its final assignment. It is a single loop over the Anthropic Messages API with Claude
Opus 5.5. Claude gets web search, web fetch and code execution as server tools. Three things
run on this Space because the hosted tools don't cover them: Stockfish for chess positions, a
YouTube transcript and frame fetcher, and <code>open_url</code>, which opens the addresses
Claude works out itself, such as an API query or an old Wikipedia revision.</p>
<p>Attachments are sorted out before the model sees a question. Images go in as images, audio
is transcribed with faster-whisper, and spreadsheets or code files land in the code execution
container. When the course API has no file for a question, the attachment is taken from the
GAIA dataset on the Hub instead, and nothing else is read from there. All the files are
fetched before the first model call, and if one is missing the run does not start. Four
questions run at a time, and every answer has to end with a <code>FINAL ANSWER:</code> line.</p>
<h2>Rules it is held to</h2>
<ul>
<li>No answers in the code: no branching on task IDs or question text, no answer cache in
the repo.</li>
<li>The agent cannot search huggingface.co or hf.space, which is where the GAIA dataset and
other people's submissions live.</li>
<li>Tuning happens on GAIA validation questions outside the course's 20, and only as general
fixes. Nothing is aimed at a single question.</li>
<li>The official run was made once, from the owner's computer, with the same code. YouTube
asks this Space to prove it isn't a bot, so the agent can't watch videos here. The script
solved every question from scratch and sent whatever came out.</li>
</ul>
<h2>Who can press Run</h2>
<p>The Space runs on its owner's Anthropic key, so the server checks the signed-in Hugging
Face username and turns everyone else away before a single API call goes out. The answers to
the course questions are shown only to the owner, during the run. Visitors see the official
run on the Run tab, without its questions and answers, and the Showcase tab has full traces of
a few demo questions that are not from GAIA.</p>
<p>Once started, a run goes on when the tab is closed and submits its answers itself. If
nothing was answered, or more than a quarter of the questions failed, it is not submitted,
so the score already on the leaderboard stays.</p>
<h2>Source</h2>
<p><a href="{REPO_URL}" target="_blank" rel="noopener">{REPO_URL.removeprefix("https://")}</a></p>
</div>
"""

CSS = """
:root, .dark { color-scheme: dark; }
body, gradio-app { background: #08090a !important; }
.gradio-container {
  max-width: none !important; padding: 0 0 56px !important; margin: 0 !important;
  background: #08090a; color: #f7f8f8; font-family: Inter, system-ui, sans-serif;
  letter-spacing: -0.011em; overflow-x: clip; --q-inset: max(24px, calc(50vw - 596px));
}
.gradio-container .main, .gradio-container .wrap, .gradio-container .contain { padding: 0; }
.gradio-container .column, .gradio-container .row { gap: 0; }
.gradio-container .block { background: transparent; border: 0; border-radius: 0; padding: 0; }
.gradio-container .block > .wrap { display: none !important; }
.gradio-container .html-container { padding: 0; }
#q-title { display: none; }
.gradio-container .generating { border: 0 !important; animation: none !important; }
.gradio-container a { color: #f7f8f8; }
.gradio-container a:hover { color: #bcff2f; }
.gradio-container button:focus-visible { outline: 2px solid #f7f8f8; outline-offset: 2px; }
footer { display: none !important; }
@keyframes q-pulse { 0%, 100% { opacity: 1; } 50% { opacity: .35; } }
.live { animation: q-pulse 1.4s ease-in-out infinite; animation-delay: var(--q-phase, 0s); }
@media (prefers-reduced-motion: reduce) { .live, #q-run::before { animation: none !important; } }

/* Header: brand, tab links, account. The tab bar is the header row; the other two sit on it. */
#q-tabs > .tab-wrapper {
  height: auto; padding: 14px var(--q-inset) 14px calc(var(--q-inset) + 108px);
  border-bottom: 1px solid #23252a; margin: 0;
}
#q-tabs .tab-container { height: 44px; gap: 22px; align-items: center; }
#q-tabs .tab-container::after { display: none; }
#q-tabs .tab-container button {
  padding: 0; height: 44px; border: 0; background: none; font: 400 14px Inter, sans-serif;
  letter-spacing: -0.011em; color: #8a8f98;
}
#q-tabs .tab-container button:hover, #q-tabs .tab-container button.selected { color: #f7f8f8; }
#q-tabs .tab-container button::after { display: none; }
#q-tabs .tabitem { padding: 0; border: 0; }
#q-brand {
  position: absolute; top: 0; left: var(--q-inset); height: 72px; width: auto; z-index: 2;
  display: flex; align-items: center; color: #f7f8f8;
}
#q-account {
  position: absolute; top: 14px; right: var(--q-inset); width: auto; z-index: 2;
  align-items: center; gap: 14px; flex-wrap: nowrap; font-size: 14px;
}
#q-account > * { flex: none; width: auto; min-width: 0; }
#q-login {
  min-height: 44px; padding: 0 18px; background: transparent; color: #f7f8f8;
  border: 1px solid #3a3d44; border-radius: 999px; font: 510 14px Inter, sans-serif;
  box-shadow: none;
}
#q-login:hover { border-color: #5a5e66; }

/* Run and Showcase: one grid. The progress markup's parts become grid items next to the
   buttons, so the Run button can sit under the headline and the icon on FIG 0.1. */
.q-page {
  display: grid !important; max-width: 1240px; margin: 0 auto; padding: 0 24px;
  grid-template-columns: minmax(0, 532fr) 48px minmax(0, 252fr) 40px minmax(0, 320fr);
  grid-template-rows: 56px repeat(4, auto) 40px auto 40px auto auto 1fr;
}
.q-page > .q-flat, .q-flat > .html-container, .q-flat > .html-container > div, .q-progress {
  display: contents;
}
/* Both lean on the line between them, which keeps them centred next to FIG 0.1. */
.q-head { grid-column: 1; grid-row: 3; align-self: end; }
.q-page > .q-cta { grid-column: 1; grid-row: 4; align-self: start; margin-top: 28px; gap: 14px; }
.q-fig {
  grid-column: 3 / 6; grid-row: 2 / 6; align-self: start; margin: 0;
  border-left: 1px solid #23252a; padding-left: 32px;
}
.q-fig-head {
  display: flex; justify-content: space-between; align-items: center; gap: 12px;
  min-height: 44px; padding-right: 56px;
}
.q-page > .tl-open { grid-column: 5; grid-row: 2 / 6; align-self: start; justify-self: end; }
.q-counters { grid-column: 1 / -1; grid-row: 7; position: relative; }
.q-counters::before {
  content: ""; position: absolute; top: 0; bottom: 0; left: 50%; width: 100vw;
  transform: translateX(-50%); border-top: 1px solid #23252a; border-bottom: 1px solid #23252a;
  pointer-events: none;
}
.q-now { grid-column: 1 / 4; grid-row: 9; }
.q-page > .q-table { grid-column: 1 / 4; grid-row: 10; margin-top: 32px; }
.q-page > .q-official { grid-column: 1 / -1; grid-row: 9; }
.q-page > .q-trace {
  grid-column: 5; grid-row: 9 / 12; align-self: start;
  border-left: 1px solid #23252a; padding-left: 28px;
}
.q-cta-row { align-items: center; gap: 16px; flex-wrap: wrap; }
.q-cta-row > * { flex: none; width: auto; min-width: 0; }
.q-cta-row > .q-note { flex: 0 1 auto; max-width: 100%; }
#q-run {
  min-height: 46px; padding: 0 20px; background: #f7f8f8; color: #08090a; border: 0;
  border-radius: 999px; font: 510 15px Inter, sans-serif; letter-spacing: -0.011em;
  gap: 10px; box-shadow: none; opacity: 1;
}
#q-run:hover:not(:disabled) { background: #d0d3d8; }
#q-run:disabled { cursor: default; }
#q-run:disabled::before {
  content: ""; width: 8px; height: 8px; border-radius: 50%; background: #08090a;
  animation: q-pulse 1.4s ease-in-out infinite;
}
.q-icon {
  width: 44px; min-width: 44px; height: 44px; padding: 0; flex: none; font-size: 0;
  color: transparent; background: transparent no-repeat center; border: 1px solid #3a3d44;
  border-radius: 8px; box-shadow: none; z-index: 1;
}
.q-icon:hover { border-color: #5a5e66; }
.tl-open {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke-linecap='round'%3E%3Cpath d='M3.5 3v18' stroke='%235a5e66' stroke-width='1.4'/%3E%3Cpath d='M6 6.5h8M9 12h11M7 17.5h6' stroke='%23f7f8f8' stroke-width='2'/%3E%3Cpath d='M17 15v5' stroke='%23bcff2f' stroke-width='1.4' stroke-dasharray='1.5 1.5'/%3E%3C/svg%3E");
}
.tl-close {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%23f7f8f8' stroke-width='1.8' stroke-linecap='round'%3E%3Cpath d='M6 6l12 12M18 6L6 18'/%3E%3C/svg%3E");
}
.qt { border-collapse: collapse; width: 100%; font-size: 14px; }
.qt th {
  font-weight: 400; font-size: 12px; color: #8a8f98; text-align: left; padding: 10px 12px;
  border: 0; border-bottom: 1px solid #23252a; background: none;
}
.qt td {
  padding: 12px; border: 0; border-bottom: 1px solid #23252a; vertical-align: top;
  color: #f7f8f8;
}
.qt tbody tr:last-child td { border-bottom: 0; }
.q-clamp {
  display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; overflow: hidden;
}
.q-clamp-4 { -webkit-line-clamp: 4; }

/* The timeline dialog: a fixed layer over the page, which stays behind it, dimmed. */
.tl-modal {
  position: fixed !important; inset: 0; z-index: 1000; display: flex !important;
  flex-direction: column; align-items: center; padding: 88px 16px 24px; overflow-y: auto;
  background: rgba(4, 5, 6, .74);
}
.tl-dialog {
  position: relative; flex: none !important; width: 100%; max-width: 1120px;
  background: #0d0e10; border: 1px solid #2c2e33; border-radius: 12px;
  padding: 20px 24px 24px; gap: 12px !important; box-shadow: 0 24px 80px rgba(0, 0, 0, .6);
}
.tl-dialog > .tl-close { position: absolute; top: 20px; right: 24px; }

/* Traces and About */
.q-narrow { max-width: 1240px; margin: 0 auto; padding: 40px 24px 0; gap: 0; }
.q-lede { margin: 0 0 20px; font-size: 15px; color: #8a8f98; max-width: 68ch; }
.q-narrow .gr-accordion { border-bottom: 1px solid #23252a; }
.q-narrow .gr-accordion > .label-wrap {
  padding: 14px 0; font: 400 13px 'JetBrains Mono', monospace; color: #f7f8f8;
}
.q-narrow .gr-accordion .icon { color: #8a8f98; font-size: 10px; }
.q-narrow .gr-accordion .prose {
  max-width: 88ch; padding-bottom: 18px; font-size: 14px; line-height: 1.6; color: #d0d3d8;
}
.q-narrow .gr-accordion .prose strong { color: #f7f8f8; font-weight: 510; }
.q-narrow .gr-accordion .prose code {
  padding: 0; border: 0; background: none; color: #8a8f98;
  font: 400 13px 'JetBrains Mono', monospace; overflow-wrap: anywhere;
}
.q-about { max-width: 68ch; font-size: 15px; line-height: 1.6; color: #d0d3d8; }
.q-about h2 {
  margin: 36px 0 10px; font: 510 20px/1.2 Inter, sans-serif; letter-spacing: -0.02em;
  color: #f7f8f8;
}
.q-about h2:first-child { margin-top: 0; }
.q-about p { margin: 0 0 12px; }
.q-about ul { margin: 0; padding-left: 18px; }
.q-about li { margin-bottom: 6px; }
.q-about code { font: 400 13px 'JetBrains Mono', monospace; color: #f7f8f8; background: none; }

@media (max-width: 900px) {
  #q-tabs > .tab-wrapper { padding-bottom: 74px; }
  #q-account { top: 72px; left: var(--q-inset); right: auto; flex-direction: row-reverse; }
  .q-page { grid-template-columns: minmax(0, 1fr); grid-template-rows: 40px repeat(7, auto); }
  .q-head, .q-page > .q-cta, .q-fig, .q-counters, .q-now, .q-page > .q-table,
  .q-page > .q-trace, .q-page > .q-official, .q-page > .tl-open { grid-column: 1; }
  .q-head { grid-row: 2; }
  .q-page > .q-cta { grid-row: 3; }
  .q-fig, .q-page > .tl-open { grid-row: 4; }
  .q-fig { border-left: 0; padding-left: 0; margin-top: 40px; }
  .q-page > .tl-open { margin-top: 40px; }
  .q-counters { grid-row: 5; margin-top: 40px; }
  .q-now, .q-page > .q-official { grid-row: 6; margin-top: 40px; }
  .q-page > .q-table { grid-row: 7; }
  .q-page > .q-trace { grid-row: 8; border-left: 0; padding-left: 0; margin-top: 40px; }
  .tl-modal { padding-top: 24px; }
  #q-tabs .tab-container { gap: 14px; }
  .q-fig-head { white-space: nowrap; }
  .q-fig-note { display: none; }
  .q-counters > div { grid-template-columns: 1fr 1fr !important; }
  .q-count { padding: 18px 0 !important; border-right: 0 !important; }
  .q-now li { flex-wrap: wrap; row-gap: 4px; }
  .q-now li > span:last-child { flex-basis: 100%; }
  .qt { min-width: 640px; }
}
"""  # noqa: E501


# What launch() needs besides the page itself. Gradio serves favicon_path as /favicon.ico.
LAUNCH_OPTIONS: dict[str, Any] = {
    "theme": THEME,
    "css": CSS,
    "head": HEAD,
    "favicon_path": ASSETS_DIR / "favicon.ico",
    "ssr_mode": False,  # on by default on Spaces, where Gradio's styles then override CSS
}


def _trace_updates(
    view: RunView, accordions: Sequence[gr.Accordion], bodies: Sequence[gr.Markdown]
) -> dict[Any, Any]:
    """Traces tab: show the accordions of the tasks that just finished."""
    updates: dict[Any, Any] = {}
    if view.fresh:
        for accordion in accordions:
            updates[accordion] = gr.Accordion(visible=False)
    for index, record in view.finished:
        if index >= len(accordions):
            continue
        title = ui.trace_title(index, record)
        updates[accordions[index]] = gr.Accordion(label=title, visible=True)
        updates[bodies[index]] = ui.trace_markdown(record)
    return updates


def _html(value: str, **kwargs: Any) -> gr.HTML:  # noqa: ANN401
    """A gr.HTML that keeps our own styling: no default prose CSS, no click event."""
    return gr.HTML(value, apply_default_css=False, js_on_load=None, **kwargs)


def build_demo(
    showcase_path: Path = SHOWCASE_PATH, official_path: Path = OFFICIAL_PATH
) -> gr.Blocks:
    """Lay the page out and wire the events. Launching is left to the caller."""
    # The Run tab shows the graded run until the owner starts a new one.
    official = load_official(official_path)
    # The touch icon is the one file the page fetches from assets/ by URL.
    gr.set_static_paths(paths=[ASSETS_DIR])
    with gr.Blocks(title=ui.PAGE_TITLE, fill_width=True) as demo:
        page_title = _html(ui.title_html(ui.page_title()), elem_id="q-title")
        _html(BRAND_HTML, elem_id="q-brand")
        with gr.Row(elem_id="q-account"):
            who = _html("", elem_id="q-who")
            gr.LoginButton(
                "Log in", logout_value="Log out", variant="secondary", icon=None, elem_id="q-login"
            )

        with gr.Tabs(elem_id="q-tabs"):
            with gr.Tab("Run", id="run"):
                with gr.Column(elem_classes="q-page"):
                    progress = _html(
                        ui.official_html(official)
                        if official
                        else ui.progress_html([], {}, 0, 0.0, 0.0),
                        elem_classes="q-flat",
                    )
                    with gr.Column(elem_classes="q-cta"):
                        with gr.Row(elem_classes="q-cta-row"):
                            run_button = gr.Button(RUN_LABEL, elem_id="q-run")
                            _html(RUN_NOTE_HTML, elem_classes="q-note")
                        status = _html("", elem_id="q-status")
                    recorded = _html(
                        ui.official_timeline_html(official) if official else "",
                        elem_classes="q-official",
                        visible=official is not None,
                    )
                    open_timeline = gr.Button(
                        "Open the timeline",
                        elem_classes="q-icon tl-open",
                        visible=official is None,
                    )
                    table = _html(
                        ui.table_html(ui.records_table([], {}, ())),
                        elem_classes="q-table",
                        visible=official is None,
                    )
                    trace = _html(
                        ui.trace_html(None), elem_classes="q-trace", visible=official is None
                    )
                with gr.Column(visible=False, elem_classes="tl-modal") as modal:
                    with gr.Column(elem_classes="tl-dialog"):
                        _html(TIMELINE_TITLE_HTML)
                        close_timeline = gr.Button(
                            "Close the timeline", elem_classes="q-icon tl-close"
                        )
                        timeline = _html(ui.timeline_html([], {}, ui.IDLE_BLOCKS, 0.0, 0.0))

            with gr.Tab("Traces", id="traces"):
                with gr.Column(elem_classes="q-narrow"):
                    _html(
                        '<p class="q-lede">Every question of your own run gets a panel here as '
                        "soon as it finishes. The panels live in this browser tab only; "
                        "visitors see the Showcase tab instead.</p>"
                    )
                    accordions: list[gr.Accordion] = []
                    bodies: list[gr.Markdown] = []
                    for _ in range(TRACE_SLOTS):
                        with gr.Accordion("", open=False, visible=False) as accordion:
                            bodies.append(gr.Markdown("", latex_delimiters=[]))
                        accordions.append(accordion)

            with gr.Tab("Showcase", id="showcase"):
                _showcase_tab(load_showcase(showcase_path))

            with gr.Tab("About", id="about"):
                with gr.Column(elem_classes="q-narrow"):
                    _html(ABOUT_HTML)

        def show_account(profile: gr.OAuthProfile | None) -> str:
            username = profile.username if profile is not None else None
            return ui.account_html(username, os.getenv(OWNER_ENV))

        def updates_for(view: RunView) -> dict[Any, Any]:
            updates: dict[Any, Any] = _trace_updates(view, accordions, bodies)
            if view.status is not None:
                updates[status] = ui.status_html(view.status)
            for component, value in (
                (progress, view.progress),
                (timeline, view.timeline),
                (table, view.table),
                (trace, view.trace),
            ):
                if value is not None:
                    updates[component] = value
            if view.fresh:  # a run takes the graded one's place on the page
                updates[recorded] = gr.HTML(visible=False)
                updates[open_timeline] = gr.Button(visible=True)
                updates[table] = gr.HTML(view.table, visible=True)
                updates[trace] = gr.HTML(view.trace, visible=True)
            if view.button is not None:
                updates[run_button] = gr.Button(view.button, interactive=False)
            if view.title is not None:
                updates[page_title] = ui.title_html(view.title)
            return updates

        def stream(profile: gr.OAuthProfile | None) -> Iterator[dict[Any, Any]]:
            # When the page is closed this generator just stops; the run goes on.
            for view in run_and_submit(profile):
                try:
                    updates = updates_for(view)
                except Exception as exc:
                    logger.error("page update failed: %s", type(exc).__name__)
                    continue
                yield updates

        demo.load(show_account, None, who)
        # Three steps: lock the button at once, run, give the button back. The run step has
        # no concurrency limit, so a second click is refused by RUN_LOCK straight away
        # instead of waiting in Gradio's queue for the first run to end.
        run_button.click(
            lambda: gr.Button("Starting…", interactive=False), None, run_button, queue=False
        ).then(
            stream,
            None,
            [
                status,
                progress,
                timeline,
                table,
                trace,
                recorded,
                open_timeline,
                run_button,
                page_title,
                *accordions,
                *bodies,
            ],
            concurrency_limit=None,
            show_progress="hidden",
        ).then(
            lambda: (gr.Button(RUN_LABEL, interactive=True), ui.title_html(ui.page_title())),
            None,
            [run_button, page_title],
            queue=False,
        )
        open_timeline.click(lambda: gr.Column(visible=True), None, modal, queue=False)
        close_timeline.click(lambda: gr.Column(visible=False), None, modal, queue=False)
    return demo


def _showcase_tab(records: Sequence[AnswerRecord]) -> None:
    """The Run layout again, filled from recorded demo runs instead of a live one."""
    if not records:
        with gr.Column(elem_classes="q-narrow"):
            _html('<p class="q-lede">No showcase run yet.</p>')
        return
    tasks = [Task(record.task_id, record.question) for record in records]
    order = [task.task_id for task in tasks]
    started = min(record.started_at for record in records)
    ended = max(record.started_at + record.duration_s for record in records)
    done = {record.task_id: record for record in records}
    last = max(records, key=lambda record: record.started_at + record.duration_s)
    last_label = ui.task_label(order.index(last.task_id))
    with gr.Column(elem_classes="q-page"):
        _html(
            ui.progress_html(records, {}, len(records), started, ended, order),
            elem_classes="q-flat",
        )
        open_timeline = gr.Button("Open the timeline", elem_classes="q-icon tl-open")
        _html(
            ui.table_html(
                ui.records_table(tasks, done, ()), last_label, "demo questions, not GAIA"
            ),
            elem_classes="q-table",
        )
        _html(ui.trace_html(last, last_label), elem_classes="q-trace")
    with gr.Column(visible=False, elem_classes="tl-modal") as modal:
        with gr.Column(elem_classes="tl-dialog"):
            _html(TIMELINE_TITLE_HTML)
            close_timeline = gr.Button("Close the timeline", elem_classes="q-icon tl-close")
            _html(ui.timeline_html(records, {}, len(records), started, ended, order))
    open_timeline.click(lambda: gr.Column(visible=True), None, modal, queue=False)
    close_timeline.click(lambda: gr.Column(visible=False), None, modal, queue=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    # Asked the way the chess tool asks: the binary may sit outside PATH.
    try:
        stockfish = find_stockfish()
    except ToolError:
        stockfish = "not found"
    logger.info("stockfish: %s", stockfish)
    logger.info("ffmpeg: %s", shutil.which("ffmpeg") or "not found")
    # Attachments the course API no longer serves come from the gated GAIA dataset.
    logger.info("HF_TOKEN set: %s", "yes" if os.getenv("HF_TOKEN") else "no")
    # The page is built here and not at import: off Spaces, Gradio's sign-in stand-in
    # looks up the local Hugging Face account as soon as a page with a login button exists.
    demo = build_demo()
    # A run takes about two minutes; four slots keep page loads moving meanwhile.
    demo.queue(default_concurrency_limit=4).launch(**LAUNCH_OPTIONS)


if __name__ == "__main__":
    main()

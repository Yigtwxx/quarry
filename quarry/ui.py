"""Pure helpers for the Space page: owner check, table, traces, progress and timeline markup.

No Gradio in here. Questions, answers, tool summaries and error text come from outside,
so every function escapes them before they go into HTML or Markdown.
"""

import html
import math
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import pandas as pd

from quarry.config import CONCURRENCY
from quarry.models import AnswerRecord, Task, ToolCall

BlockState = Literal["done", "run", "wait"]

TEXT = "#f7f8f8"
MUTED = "#8a8f98"
LINE = "#23252a"
DIM = "#3a3d44"
FAINT = "#5a5e66"
GROUND = "#08090a"
LIME = "#bcff2f"  # tasks in progress, nothing else
CORAL = "#ff6b5e"  # a failed tool call, nothing else
BAR = "#d0d3d8"
MONO = "'JetBrains Mono', monospace"

PAGE_TITLE = "Quarry"
IDLE_BLOCKS = 20  # the course hands out twenty questions; drawn as waiting before a run
PULSE_S = 1.4
TABLE_COLUMNS = ["Task", "Question", "Status", "Answer", "Tools", "Time (s)", "Cost ($)"]
STEP_PREPARING = "prepare · getting the task file ready"
STEP_READING = "model · reading the question"
MAX_TRACE_STEPS = 12
MIN_AXIS_S = 8 * 60
MAX_FAILED_SHARE = 0.25  # a run with more failed questions than this is not submitted

_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty"
).split()
_TOOL_PHRASES = {
    "web_search": "web search",
    "web_fetch": "web pages",
    "open_url": "web pages",
    "code_execution": "code",
    "bash_code_execution": "code",
    "text_editor_code_execution": "code",
    "chess_best_move": "a chess engine",
    "youtube_transcript": "a video transcript",
    "youtube_frames": "video frames",
}
_TOOL_SHORT = {
    "web_search": "search",
    "web_fetch": "fetch",
    "open_url": "open",
    "code_execution": "code",
    "bash_code_execution": "code",
    "text_editor_code_execution": "code",
    "chess_best_move": "engine",
    "youtube_transcript": "transcript",
    "youtube_frames": "frames",
}
_STATUS_WORDS = {
    "ok": "answered",
    "no_answer": "no answer",
    "refusal": "refused",
    "timeout": "timed out",
    "error": "failed",
}
# Every ASCII punctuation mark except "&" and ";", which the HTML entities need.
_MD_SPECIAL = re.compile(r"([!-%'-/:<-@\[-`{-~])")
_FIRST_VALUE = re.compile(r"""^\{'\w+': (['"])(.*?)(?:\1(?:, '|\})|$)""", re.DOTALL)


@dataclass
class RunningTask:
    """What the page knows about a task that is being solved right now."""

    started_at: float
    tool_times: list[float]  # seconds since started_at, one per tool call seen so far
    failed_tool_times: list[float]
    last_step: str  # "web_fetch · {'url': 'https://...'}"


@dataclass(frozen=True)
class OfficialRun:
    """The graded run as the page shows it: timings and tool names, no questions or answers."""

    day: date
    correct: int  # the score the course gave it
    records: list[AnswerRecord]  # in question order, started_at in seconds into the run

    @property
    def elapsed(self) -> float:
        return max(record.started_at + record.duration_s for record in self.records)

    @property
    def cost_usd(self) -> float:
        return sum(record.cost_usd for record in self.records)


@dataclass(frozen=True)
class _Slot:
    """One question's place on the page: finished, in progress, or still waiting."""

    record: AnswerRecord | None = None
    live: RunningTask | None = None

    @property
    def state(self) -> BlockState:
        if self.record is not None:
            return "done"
        return "run" if self.live is not None else "wait"

    @property
    def recovered(self) -> bool:
        if self.record is not None:
            return any(not call.ok for call in self.record.tool_calls)
        return self.live is not None and bool(self.live.failed_tool_times)


# --- small formatters ---------------------------------------------------------------------


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _md(value: object) -> str:
    """Untrusted text as inert Markdown: one line, no markup, no HTML, no auto-links."""
    flat = " ".join(str(value).split())
    return _MD_SPECIAL.sub(r"\\\1", html.escape(flat, quote=False))


def _main_input(detail: str) -> str:
    """The first value of a tool input as a summary prints it: "{'url': 'https://...'}".

    A summary is a cut-off repr, so this only tidies it for display. Text that does not
    look like that comes back unchanged.
    """
    match = _FIRST_VALUE.match(detail)
    return match.group(2) if match else detail


def task_label(index: int) -> str:
    return f"t-{index + 1:02d}"


def _word(count: int) -> str:
    return _WORDS[count] if 0 <= count < len(_WORDS) else str(count)


def _clock(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def _span(seconds: float) -> str:
    total = max(0, round(seconds))
    return f"{total}s" if total < 60 else f"{total // 60}m {total % 60:02d}s"


def _pct(value: float) -> str:
    return f"{max(0.0, min(100.0, value)):.2f}".rstrip("0").rstrip(".") + "%"


def _tokens(count: int) -> str:
    return str(count) if count < 1000 else f"{count / 1000:.1f}k"


def _join(items: Sequence[str]) -> str:
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _split_step(step: str) -> tuple[str, str]:
    name, _, detail = step.partition(" · ")
    return name, detail


def step_text(summary: str) -> str:
    """A tool summary ("web_fetch {'url': ...}") as a RunningTask.last_step line."""
    name, _, detail = summary.partition(" ")
    # One line on the page: a line break inside code arrives as a backslash and an "n".
    return f"{name} · {_main_input(detail).replace('\\n', ' ')}" if detail else name


# --- who may run, what gets submitted -----------------------------------------------------


def can_run(username: str | None, owner: str | None) -> bool:
    """Only the signed-in owner may start a run; the comparison ignores case."""
    if not username or not owner:
        return False
    return username.strip().casefold() == owner.strip().casefold()


def ordered_answers(tasks: Sequence[Task], done: Mapping[str, AnswerRecord]) -> list[AnswerRecord]:
    """One record per task, in question order. A task without a record gets an empty answer."""
    return [
        done.get(task.task_id) or AnswerRecord(task.task_id, task.question, "", "error")
        for task in tasks
    ]


def failed_count(records: Iterable[AnswerRecord]) -> int:
    """Questions the run broke on. One that merely got no answer is not counted."""
    return sum(1 for record in records if record.status == "error")


def should_submit(records: Iterable[AnswerRecord]) -> bool:
    """A submission replaces the score that is already there, so a broken run is held back.

    Broken means that nothing was answered, or that more than a quarter of the questions
    failed outright.
    """
    records = list(records)
    answered = any(record.status == "ok" for record in records)
    return answered and failed_count(records) <= len(records) * MAX_FAILED_SHARE


def account_html(username: str | None, owner: str | None) -> str:
    if not username:
        return ""
    role = "owner" if can_run(username, owner) else "visitor"
    return f'<span style="color: {MUTED}">{_esc(username)} · {role}</span>'


def page_title(answered: int | None = None, total: int = 0) -> str:
    """The browser tab title: "Quarry", or "12/20 · Quarry" while a run is going."""
    return PAGE_TITLE if answered is None else f"{answered}/{total} · {PAGE_TITLE}"


def title_html(title: str) -> str:
    """A hidden holder for the tab title; a few lines of script in the page copy it over."""
    return f'<span data-title="{_esc(title)}"></span>'


def status_html(text: str) -> str:
    """The line under the Run button."""
    if not text:
        return ""
    return f'<p role="status" style="margin: 0; font-size: 14px; color: {TEXT}">{_esc(text)}</p>'


# --- FIG 0.3: the questions table ---------------------------------------------------------


def _tools_summary(calls: Sequence[ToolCall]) -> str:
    """ "search ×2, fetch, frames ✕": calls per tool, failed ones apart and marked."""
    counts: dict[tuple[str, bool], int] = {}
    for call in calls:
        key = (_TOOL_SHORT.get(call.name, call.name), call.ok)
        counts[key] = counts.get(key, 0) + 1
    parts = []
    for (name, ok), count in counts.items():
        label = name if ok else f"{name} ✕"
        parts.append(f"{label} ×{count}" if count > 1 else label)
    return ", ".join(parts)


def records_table(
    tasks: Sequence[Task], done: Mapping[str, AnswerRecord], running: Collection[str]
) -> pd.DataFrame:
    """One row per task in question order, whatever state it is in."""
    rows: list[tuple[str, str, str, str, str, float | None, float | None]] = []
    for index, task in enumerate(tasks):
        label = task_label(index)
        record = done.get(task.task_id)
        if record is not None:
            rows.append(
                (
                    label,
                    task.question,
                    _STATUS_WORDS.get(record.status, record.status),
                    record.answer,
                    _tools_summary(record.tool_calls),
                    round(record.duration_s, 1),
                    round(record.cost_usd, 4),
                )
            )
        else:
            status = "solving" if task.task_id in running else "waiting"
            rows.append((label, task.question, status, "", "", None, None))
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def _tools_cell(tools: str) -> str:
    if not tools:
        return "—"
    parts = [
        f'<span style="color: {CORAL}">{_esc(part)}</span>' if "✕" in part else _esc(part)
        for part in tools.split(", ")
    ]
    return ", ".join(parts)


def table_html(frame: pd.DataFrame, selected: str | None = None, note: str = "") -> str:
    """FIG 0.3. `frame` comes from records_table; `selected` is the row FIG 0.4 shows."""
    mono = f"font-family: {MONO}"
    rows: list[str] = []
    for row in frame.itertuples(index=False):
        label, question, status, answer, tools, seconds, cost = row
        id_color, question_color, quiet = TEXT, TEXT, MUTED
        if status == "answered":
            answer_cell = f'<td style="font: 400 14px {MONO}">{_esc(answer)}</td>'
        elif status == "solving":
            id_color = LIME
            answer_cell = f'<td style="color: {LIME}">in progress</td>'
        elif status == "waiting":
            id_color, question_color, quiet = FAINT, MUTED, FAINT
            answer_cell = f'<td style="color: {FAINT}">waiting</td>'
        else:
            answer_cell = f'<td style="color: {MUTED}; white-space: nowrap">{_esc(status)}</td>'
        finished = not pd.isna(seconds)
        time_cell = _span(seconds) if finished else "—"
        cost_cell = f"${cost:.2f}" if finished else "—"
        shade = ' style="background: #111214"' if selected is not None and label == selected else ""
        rows.append(
            f"<tr{shade}>"
            f'<td style="font: 400 13px {MONO}; color: {id_color}; white-space: nowrap">'
            f"{_esc(label)}</td>"
            f'<td style="color: {question_color}"><div class="q-clamp">{_esc(question)}</div></td>'
            f"{answer_cell}"
            f'<td style="color: {quiet}">{_tools_cell(tools)}</td>'
            f'<td style="text-align: right; {mono}; color: {quiet}; white-space: nowrap">'
            f"{time_cell}</td>"
            f'<td style="text-align: right; {mono}; color: {quiet}">{cost_cell}</td>'
            "</tr>"
        )
    if not rows:
        rows.append(
            f'<tr><td colspan="6" style="color: {FAINT}">'
            "The questions are listed here once a run starts.</td></tr>"
        )
    return (
        f'<div style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px; '
        f'font: 400 12px {MONO}; color: {MUTED}; padding-bottom: 4px">'
        f"<span>FIG 0.3 · QUESTIONS</span><span>{_esc(note)}</span></div>"
        f'<div style="overflow-x: auto; border-top: 1px solid {LINE}"><table class="qt">'
        '<thead><tr><th scope="col">Task</th><th scope="col">Question</th>'
        '<th scope="col">Answer</th><th scope="col">Tools</th>'
        '<th scope="col" style="text-align: right">Time</th>'
        '<th scope="col" style="text-align: right">Cost</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


# --- FIG 0.4 and the Traces tab -----------------------------------------------------------


def _outcome(record: AnswerRecord) -> str:
    """Why there is no answer: the status in words, plus the error class if there is one."""
    word = _STATUS_WORDS.get(record.status, record.status)
    return f"{word} ({record.error})" if record.error else word


def _trace_step(call: ToolCall) -> str:
    name, _, detail = call.summary.partition(" ")
    dot = (
        f'<span style="position: absolute; left: -4px; top: 6px; width: 7px; height: 7px; '
        f"border-radius: 50%; border: 1px solid {TEXT if call.ok else CORAL}; "
        f'background: {GROUND}; box-sizing: border-box"></span>'
    )
    label = _esc(call.name or name) + ("" if call.ok else " · failed")
    # The summary holds a repr, so a line break in code arrives as a backslash and an "n".
    shown = _main_input(detail).replace("\\n", "\n")
    body = (
        f'<pre style="margin: 6px 0 0; padding: 10px 12px; border: 1px solid {LINE}; '
        f"border-radius: 6px; font: 400 12px/1.5 {MONO}; color: {BAR}; white-space: pre-wrap; "
        f'overflow-wrap: anywhere; background: none">{_esc(shown)}</pre>'
        if detail
        else ""
    )
    return (
        f'<li style="position: relative; padding: 0 0 18px 18px">{dot}'
        f'<div style="font-size: 12px; color: {MUTED if call.ok else CORAL}">{label}</div>'
        f"{body}</li>"
    )


def trace_html(record: AnswerRecord | None, label: str = "") -> str:
    """FIG 0.4: the steps of one finished task down a vertical line, the answer last."""
    head_style = (
        f"display: flex; justify-content: space-between; gap: 12px; font: 400 12px {MONO}; "
        f"color: {MUTED}; padding-bottom: 12px; border-bottom: 1px solid {LINE}"
    )
    if record is None:
        return (
            f'<div style="{head_style}"><span>FIG 0.4 · TRACE</span></div>'
            f'<p style="margin: 16px 0 0; font-size: 15px; color: {FAINT}">'
            "The steps of the last finished question show up here.</p>"
        )
    calls = record.tool_calls
    shown = calls[-MAX_TRACE_STEPS:]
    steps = [_trace_step(call) for call in shown]
    if len(shown) < len(calls):
        steps.insert(
            0,
            f'<li style="padding: 0 0 18px 18px; font-size: 12px; color: {FAINT}">'
            f"{len(calls) - len(shown)} earlier calls are in the Traces tab</li>",
        )
    if record.status == "ok":
        end_label, end_text = "final answer", _esc(record.answer)
    else:
        end_label, end_text = "no answer", _esc(_outcome(record))
    steps.append(
        '<li style="position: relative; padding: 0 0 0 18px">'
        f'<span style="position: absolute; left: -5px; top: 6px; width: 9px; height: 9px; '
        f'border-radius: 50%; background: {TEXT}"></span>'
        f'<div style="font-size: 12px; color: {MUTED}">{end_label}</div>'
        f'<div style="font: 510 30px/1.2 Inter, sans-serif; overflow-wrap: anywhere">'
        f"{end_text}</div></li>"
    )
    usage = record.usage
    tokens_in = (
        usage.input_tokens + usage.cache_read_input_tokens + usage.cache_creation_input_tokens
    )
    count = f"{len(calls)} tool call{'' if len(calls) == 1 else 's'}"
    fact = f"margin: 4px 0 0; font: 400 13px {MONO}"
    return (
        f'<div style="{head_style}"><span>FIG 0.4 · TRACE {_esc(label)}</span>'
        f"<span>{count}</span></div>"
        f'<p style="margin: 16px 0 20px; font-size: 15px; color: {MUTED}">'
        f'<span class="q-clamp q-clamp-4">{_esc(record.question)}</span></p>'
        f'<ol style="list-style: none; margin: 0 0 0 4px; padding: 0; '
        f'border-left: 1px solid {DIM}">{"".join(steps)}</ol>'
        '<dl style="margin: 20px 0 0; display: grid; grid-template-columns: '
        f'repeat(2, minmax(0, 1fr)); gap: 12px; border-top: 1px solid {LINE}; padding-top: 14px">'
        f'<div><dt style="font-size: 12px; color: {MUTED}">tokens in / out</dt>'
        f'<dd style="{fact}">{_tokens(tokens_in)} / {_tokens(usage.output_tokens)}</dd></div>'
        f'<div><dt style="font-size: 12px; color: {MUTED}">cost · time</dt>'
        f'<dd style="{fact}">${record.cost_usd:.2f} · {_span(record.duration_s)}</dd></div>'
        "</dl>"
    )


def trace_title(index: int, record: AnswerRecord) -> str:
    """The label of a task's panel in the Traces tab. Plain text; Gradio escapes it."""
    outcome = record.answer if record.status == "ok" else _outcome(record)
    flat = " ".join(outcome.split())
    return f"{task_label(index)} · {flat[:80]}"


def trace_markdown(record: AnswerRecord) -> str:
    """One task for the Traces tab: question, outcome, every tool call, what it cost."""
    if record.status == "ok":
        outcome = f"**Answer:** {_md(record.answer)}"
    else:
        outcome = f"**No answer:** {_md(_outcome(record))}"
    lines = [f"**Question:** {_md(record.question)}", "", outcome, ""]
    for number, call in enumerate(record.tool_calls, start=1):
        failed = "" if call.ok else " (failed)"
        lines.append(f"{number}. `{_clock(call.at_s)}` {_md(call.summary)}{failed}")
    if not record.tool_calls:
        lines.append("No tool calls.")
    usage = record.usage
    tokens_in = (
        usage.input_tokens + usage.cache_read_input_tokens + usage.cache_creation_input_tokens
    )
    lines += [
        "",
        f"{_tokens(tokens_in)} tokens in, {_tokens(usage.output_tokens)} out · "
        f"{_md(f'${record.cost_usd:.2f}')} · {_span(record.duration_s)}",
    ]
    return "\n".join(lines)


# --- FIG 0.1: the block field -------------------------------------------------------------

_COLS = 5
_SIDE = 30.0
_A = _SIDE * math.cos(math.radians(30))
_B = _SIDE / 2
_GAP = 1.22
_HEIGHT = 26.0
_ORIGIN = (300.0, 70.0)

Point = tuple[float, float]


def _polygon(points: Sequence[Point], fill: str, stroke: str, dashed: bool = False) -> str:
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    dash = ' stroke-dasharray="3 3"' if dashed else ""
    return (
        f'<polygon points="{coords}" fill="{fill}" stroke="{stroke}" stroke-width="1"{dash}>'
        "</polygon>"
    )


def _raised(point: Point) -> Point:
    return point[0], point[1] - _HEIGHT


def block_field_svg(states: Sequence[BlockState], recovered: Collection[int]) -> str:
    """FIG 0.1: one isometric block per task, five to a row, as a static SVG.

    A finished task is a white block, one in progress a lime block with its label, a
    waiting one only a dashed footprint. Indexes in `recovered` get a coral dot on top.
    """
    shapes: list[str] = []
    marks: list[str] = []  # labels and dots go on top, or nearer blocks would cut them
    xs: list[float] = []
    ys: list[float] = []
    # Painter's order: blocks further back first, so nearer ones cover them.
    cells = sorted((i % _COLS + i // _COLS, i % _COLS, i) for i in range(len(states)))
    for _, col, index in cells:
        row = index // _COLS
        x = _ORIGIN[0] + (col - row) * _A * _GAP
        y = _ORIGIN[1] + (col + row) * _B * _GAP
        north, east, south, west = (x, y - _B), (x + _A, y), (x, y + _B), (x - _A, y)
        state = states[index]
        xs += [west[0], east[0]]
        ys += [south[1], north[1] if state == "wait" else north[1] - _HEIGHT]
        if state == "wait":
            shapes.append(_polygon([north, east, south, west], "none", DIM, dashed=True))
            continue
        stroke = LIME if state == "run" else TEXT
        top = "rgba(188,255,47,.16)" if state == "run" else "rgba(247,248,248,.06)"
        shapes += [
            _polygon([west, south, _raised(south), _raised(west)], "#0d0e10", stroke),
            _polygon([south, east, _raised(east), _raised(south)], "#131417", stroke),
            _polygon([_raised(n) for n in (north, east, south, west)], top, stroke),
        ]
        if state == "run":
            marks.append(
                f'<text x="{x + 32:.1f}" y="{y - 22:.1f}" font-family="JetBrains Mono, monospace" '
                f'font-size="11" fill="{LIME}" stroke="{GROUND}" stroke-width="4" '
                f'stroke-linejoin="round" paint-order="stroke">{task_label(index)}</text>'
            )
        if index in recovered:
            marks.append(
                f'<circle cx="{x:.1f}" cy="{y - _HEIGHT:.1f}" r="3" fill="{CORAL}"></circle>'
            )
    left, top_edge = min(xs, default=0.0) - 8, min(ys, default=0.0) - 8
    width = max(xs, default=0.0) - left + 50  # room for a label right of the last column
    height = max(ys, default=0.0) - top_edge + 8
    looks = {"done": "finished", "run": "in progress in lime", "wait": "waiting as dashed outlines"}
    counts = {name: sum(1 for state in states if state == name) for name in looks}
    parts = [f"{counts[name]} {look}" for name, look in looks.items() if counts[name]]
    label = f"{len(states)} blocks in an isometric grid: {', '.join(parts)}"
    return (
        f'<svg role="img" aria-label="{label}" '
        f'viewBox="{left:.1f} {top_edge:.1f} {width:.1f} {height:.1f}" '
        f'style="display: block; width: 100%; max-width: {width * 1.75:.0f}px; height: auto; '
        f'margin-top: 12px">{"".join(shapes + marks)}</svg>'
    )


# --- the Run view -------------------------------------------------------------------------


def _slots(
    records: Sequence[AnswerRecord],
    running: Mapping[str, RunningTask],
    total: int,
    order: Sequence[str],
) -> list[_Slot]:
    """Every task's state, in question order.

    With `order` (task ids in question order) the numbering matches the table exactly.
    Without it, tasks are numbered in the order they started, which is the same thing
    unless two workers pick tasks up in the same instant.
    """
    by_id = {record.task_id: record for record in records}
    if order:
        slots = [
            _Slot(by_id.get(task_id), None if task_id in by_id else running.get(task_id))
            for task_id in order
        ]
    else:
        started = [(record.started_at, _Slot(record=record)) for record in records]
        started += [
            (live.started_at, _Slot(live=live))
            for task_id, live in running.items()
            if task_id not in by_id
        ]
        slots = [slot for _, slot in sorted(started, key=lambda pair: pair[0])]
    return slots + [_Slot()] * (total - len(slots))


def _hero_text(
    slots: Sequence[_Slot], started: bool, elapsed: float, spent: float
) -> tuple[str, str]:
    """The headline in two tones: what is answered (white), what is going on (grey)."""
    if not started:
        return (
            "Nothing has run yet.",
            f"A run answers the course's {_word(IDLE_BLOCKS)} questions, "
            f"{_word(CONCURRENCY)} at a time.",
        )
    total = len(slots)
    answered = sum(1 for s in slots if s.record is not None and s.record.status == "ok")
    unanswered = sum(1 for s in slots if s.record is not None and s.record.status != "ok")
    live = [s.live for s in slots if s.live is not None]
    complete = answered + unanswered >= total
    if answered:
        lead = f"{_word(answered).capitalize()} of {_word(total)} answered."
    else:
        lead = f"None of {_word(total)} answered{'' if complete else ' yet'}."
    rest: list[str] = []
    if complete:
        rest.append(f"The run took {_span(elapsed)} and cost ${spent:.2f}.")
    elif live:
        names = (_split_step(task.last_step)[0] for task in live)
        # Several tool names can share one phrase; say it once.
        tools = list(dict.fromkeys(_TOOL_PHRASES[name] for name in names if name in _TOOL_PHRASES))
        count = f"{_word(len(live)).capitalize()}{' more' if answered else ''}"
        using = f", using {_join(tools)}" if tools else ""
        rest.append(f"{count} {'is' if len(live) == 1 else 'are'} in progress{using}.")
    else:
        rest.append("The next ones are about to start.")
    if unanswered:
        rest.append(f"{_word(unanswered).capitalize()} ended without an answer.")
    return lead, " ".join(rest)


_BIG = "font: 510 34px/1.1 Inter, sans-serif; margin-top: 10px"


def _counter(label: str, value: str, last: bool = False, first: bool = False) -> str:
    padding = "22px 20px 22px 0" if first else "22px 20px"
    border = "" if last else f"; border-right: 1px solid {LINE}"
    return (
        f'<div class="q-count" style="padding: {padding}{border}">'
        f'<div style="font-size: 13px; color: {MUTED}; display: flex; align-items: center; '
        f'gap: 8px">{label}</div>{value}</div>'
    )


def _counters(slots: Sequence[_Slot], elapsed: float, spent: float) -> str:
    answered = sum(1 for s in slots if s.record is not None and s.record.status == "ok")
    live = [s.live for s in slots if s.live is not None]
    calls = sum(len(s.record.tool_calls) for s in slots if s.record is not None)
    calls += sum(len(task.tool_times) for task in live)
    dot = (
        f'<span class="live" style="width: 6px; height: 6px; border-radius: 50%; '
        f'background: {LIME}"></span>'
        if live
        else ""
    )
    cells = [
        _counter("Answered", _share(answered, len(slots)), first=True),
        _counter(
            f"{dot}In progress",
            f'<div style="{_BIG}; color: {LIME if live else FAINT}">{len(live)}</div>',
        ),
        _counter("Tool calls", f'<div style="{_BIG}">{calls}</div>'),
        _counter("Spent so far", f'<div style="{_BIG}">${spent:.2f}</div>'),
        _counter("Elapsed", _clock_value(elapsed), last=True),
    ]
    return _counter_row(cells)


def _share(count: int, total: int) -> str:
    return (
        f'<div style="{_BIG}; font-variant-numeric: tabular-nums">{count}'
        f'<span style="color: {FAINT}"> / {total}</span></div>'
    )


def _clock_value(seconds: float) -> str:
    return f'<div style="font: 400 30px/1.15 {MONO}; margin-top: 10px">{_clock(seconds)}</div>'


def _counter_row(cells: Sequence[str]) -> str:
    return (
        '<section class="q-counters" aria-label="Run counters"><div style="display: grid; '
        f'grid-template-columns: repeat(auto-fit, minmax(160px, 1fr))">{"".join(cells)}</div>'
        "</section>"
    )


def _now_lines(slots: Sequence[_Slot], started: bool) -> str:
    rows: list[str] = []
    live = [(index, slot.live) for index, slot in enumerate(slots) if slot.live is not None]
    for position, (index, task) in enumerate(live):
        name, detail = _split_step(task.last_step)
        border = "" if position == len(live) - 1 else "; border-bottom: 1px solid #16171a"
        rows.append(
            f'<li style="display: flex; gap: 14px; padding: 10px 0{border}">'
            f'<span style="flex: none; color: {LIME}">{task_label(index)}</span>'
            f'<span style="flex: none; width: 150px; color: {MUTED}; overflow: hidden; '
            f'text-overflow: ellipsis">{_esc(name)}</span>'
            f'<span style="min-width: 0; overflow-wrap: anywhere">{_esc(detail)}</span></li>'
        )
    if not rows:
        if not started:
            idle = "no run yet"
        elif all(slot.record is not None for slot in slots):
            idle = "the run is finished"
        else:
            idle = "waiting for the next task to start"
        rows.append(f'<li style="padding: 10px 0; color: {FAINT}">{idle}</li>')
    return (
        f'<div class="q-now"><div style="font: 400 12px {MONO}; color: {MUTED}; '
        f'padding-bottom: 12px; border-bottom: 1px solid {LINE}">FIG 0.2 · NOW</div>'
        f'<ul style="list-style: none; margin: 0; padding: 0; font: 400 13px/1.5 {MONO}">'
        f"{''.join(rows)}</ul></div>"
    )


def _legend(items: Sequence[tuple[str, str]]) -> str:
    spans = "".join(
        f'<span style="display: flex; align-items: center; gap: 8px">'
        f'<span style="{swatch}"></span>{label}</span>'
        for swatch, label in items
    )
    return spans


_ANSWERED_KEY = (f"width: 10px; height: 10px; border: 1px solid {TEXT}", "answered")
_RECOVERED_KEY = (
    f"width: 6px; height: 6px; border-radius: 50%; background: {CORAL}",
    "a tool failed, recovered",
)


def _headline(lead: str, rest: str) -> str:
    return (
        f'<div class="q-head"><h1 style="margin: 0; font-size: clamp(32px, 5vw, 46px); '
        f'line-height: 1.08; font-weight: 510; letter-spacing: -0.03em; color: {TEXT}">'
        f'{_esc(lead)} <span style="color: {MUTED}">{_esc(rest)}</span></h1></div>'
    )


def _figure(
    slots: Sequence[_Slot], title: str, note: str, legend: Sequence[tuple[str, str]]
) -> str:
    """FIG 0.1: the blocks between their title line and their legend."""
    field = block_field_svg(
        [slot.state for slot in slots],
        {index for index, slot in enumerate(slots) if slot.recovered},
    )
    return (
        f'<figure class="q-fig"><div class="q-fig-head" style="font: 400 12px {MONO}; '
        f'color: {MUTED}"><span>FIG 0.1 · {title}</span>'
        f'<span class="q-fig-note">{note}</span></div>'
        f"{field}"
        '<figcaption style="display: flex; flex-wrap: wrap; gap: 8px 20px; font-size: 13px; '
        f'color: {MUTED}; margin-top: 8px">{_legend(legend)}</figcaption></figure>'
    )


def progress_html(
    records: Sequence[AnswerRecord],
    running: Mapping[str, RunningTask],
    total: int,
    run_started_at: float,
    now: float,
    order: Sequence[str] = (),
) -> str:
    """The top of the Run view: headline, FIG 0.1, the counter row and the FIG 0.2 lines.

    `total` is 0 before a run. `order` (task ids in question order) is optional; see _slots.
    """
    started = total > 0
    slots = _slots(records, running, total if started else IDLE_BLOCKS, order)
    elapsed = max(0.0, now - run_started_at) if started else 0.0
    spent = sum(record.cost_usd for record in records)
    lead, rest = _hero_text(slots, started, elapsed, spent)
    legend = [
        _ANSWERED_KEY,
        (
            f"width: 10px; height: 10px; border: 1px solid {LIME}; "
            "background: rgba(188,255,47,.16)",
            "in progress",
        ),
        (f"width: 10px; height: 10px; border: 1px dashed {FAINT}", "waiting"),
        _RECOVERED_KEY,
    ]
    note = f"{len(slots)} blocks · {CONCURRENCY} at a time"
    return (
        # The pulse restarts whenever this markup is replaced. A negative delay taken from
        # the clock puts it back where it was, so it does not stutter on every update.
        f'<div class="q-progress" style="--q-phase: -{now % PULSE_S:.2f}s">'
        f"{_headline(lead, rest)}"
        f"{_figure(slots, 'THE RUN', note, legend)}"
        f"{_counters(slots, elapsed, spent)}"
        f"{_now_lines(slots, started)}"
        "</div>"
    )


def official_html(run: OfficialRun) -> str:
    """The top of the Run view while nobody is running it: the graded run, finished."""
    slots = [_Slot(record) for record in run.records]
    total = len(slots)
    calls = sum(len(record.tool_calls) for record in run.records)
    cells = [
        _counter("Correct", _share(run.correct, total), first=True),
        _counter("Tool calls", f'<div style="{_BIG}">{calls}</div>'),
        _counter("Cost", f'<div style="{_BIG}">${run.cost_usd:.2f}</div>'),
        _counter("Time", _clock_value(round(run.elapsed)), last=True),
    ]
    lead = f"{_word(run.correct).capitalize()} of {_word(total)} correct."
    rest = f"The official run took {_span(run.elapsed)} and cost ${run.cost_usd:.2f}."
    day = f"{run.day.day} {run.day:%B %Y}"
    return (
        f'<div class="q-progress">{_headline(lead, rest)}'
        f"{_figure(slots, 'THE OFFICIAL RUN', day, [_ANSWERED_KEY, _RECOVERED_KEY])}"
        f"{_counter_row(cells)}</div>"
    )


# --- the timeline dialog ------------------------------------------------------------------


def _ticks(times: Iterable[float], failed: Iterable[float], duration: float) -> str:
    """Tool calls as marks inside a bar; `times` and `failed` are seconds into the task."""
    span = max(duration, 0.001)
    marks = [
        f'<span style="position: absolute; left: {_pct(at / span * 100)}; top: 0; height: 6px; '
        f'width: 1.5px; background: {GROUND}"></span>'
        for at in times
    ]
    marks += [
        f'<span style="position: absolute; left: {_pct(at / span * 100)}; top: -4px; '
        f'height: 14px; width: 3px; background: {CORAL}"></span>'
        for at in failed
    ]
    return "".join(marks)


def timeline_html(
    records: Sequence[AnswerRecord],
    running: Mapping[str, RunningTask],
    total: int,
    run_started_at: float,
    now: float,
    order: Sequence[str] = (),
    min_axis_s: float = MIN_AXIS_S,
) -> str:
    """The timeline dialog's body: legend, one row per task, and the minute axis."""
    slots = _slots(records, running, total, order)
    elapsed = max(0.0, now - run_started_at)
    minutes = math.ceil(max(elapsed, min_axis_s) / 60)
    axis_s = minutes * 60
    in_flight = any(slot.record is None for slot in slots)
    now_left = _pct(elapsed / axis_s * 100)
    # Keep the "now" label inside the track when the line is near either end.
    now_shift = "0" if elapsed < axis_s * 0.08 else "-100%" if elapsed > axis_s * 0.92 else "-50%"
    now_line = (
        f'<span style="position: absolute; top: 0; bottom: 0; left: {now_left}; width: 0; '
        f'border-left: 1px dashed {LIME}"></span>'
        if in_flight
        else ""
    )
    grid = "display: grid; grid-template-columns: 56px minmax(0, 1fr) 84px"
    track = (
        "position: relative; height: 24px; background: repeating-linear-gradient(90deg, "
        f"#1c1d21 0 1px, transparent 1px {_pct(100 / minutes)})"
    )
    rows: list[str] = []
    for index, slot in enumerate(slots):
        id_color, bar, note = FAINT, "", "waiting"
        if slot.record is not None:
            record = slot.record
            calls = record.tool_calls
            id_color, note = TEXT, _span(record.duration_s)
            left = (record.started_at - run_started_at) / axis_s * 100
            width = record.duration_s / axis_s * 100
            marks = _ticks(
                (c.at_s for c in calls if c.ok),
                (c.at_s for c in calls if not c.ok),
                record.duration_s,
            )
            bar = (
                '<div style="position: absolute; top: 9px; height: 6px; '
                f'left: {_pct(left)}; width: {_pct(width)}; background: {BAR}">{marks}</div>'
            )
        elif slot.live is not None:
            task = slot.live
            so_far = max(0.0, now - task.started_at)
            id_color, note = LIME, f"{_span(so_far)} …"
            left = (task.started_at - run_started_at) / axis_s * 100
            marks = _ticks(task.tool_times, task.failed_tool_times, so_far)
            bar = (
                '<div class="live" style="position: absolute; top: 9px; height: 6px; '
                f"left: {_pct(left)}; width: {_pct(so_far / axis_s * 100)}; "
                f'background: {LIME}">{marks}</div>'
            )
        rows.append(
            f'<div style="{grid}; align-items: center; height: 24px">'
            f'<span style="font: 400 12px {MONO}; color: {id_color}">{task_label(index)}</span>'
            f'<div style="{track}">{now_line}{bar}</div>'
            f'<span style="font: 400 12px {MONO}; color: {MUTED}; text-align: right">{note}</span>'
            "</div>"
        )
    step = 1 if minutes <= 12 else 2 if minutes <= 24 else 5
    labels: list[str] = []
    # The end of the axis is always labelled; a regular label too close to it is left out.
    marks = [m for m in range(0, minutes, step) if minutes - m >= step] + [minutes]
    for minute in marks:
        shift = "0" if minute == 0 else "-100%" if minute == minutes else "-50%"
        text = f"{minute} min" if minute == minutes else str(minute)
        labels.append(
            f'<span style="position: absolute; top: 4px; left: {_pct(minute / minutes * 100)}; '
            f'transform: translateX({shift}); white-space: nowrap">{text}</span>'
        )
    if in_flight:
        labels.append(
            f'<span style="position: absolute; top: 22px; left: {now_left}; '
            f'transform: translateX({now_shift}); color: {LIME}; white-space: nowrap">'
            f"now · {_clock(elapsed)}</span>"
        )
    legend = _legend(
        [
            (f"width: 18px; height: 6px; background: {BAR}", "answered"),
            *([(f"width: 18px; height: 6px; background: {LIME}", "in progress")] * in_flight),
            (
                f"width: 18px; height: 6px; background: linear-gradient(90deg, {BAR} 0 8px, "
                f"{GROUND} 8px 10px, {BAR} 10px)",
                "tool call",
            ),
            (f"width: 3px; height: 12px; background: {CORAL}", "failed call, recovered"),
        ]
    )
    return (
        f'<div style="--q-phase: -{now % PULSE_S:.2f}s">'
        f'<div style="display: flex; flex-wrap: wrap; gap: 8px 18px; font-size: 13px; '
        f'color: {MUTED}">{legend}</div>'
        f'<div style="padding-top: 10px">{"".join(rows)}'
        f'<div style="{grid}; margin-top: 6px"><span></span>'
        f'<div style="position: relative; height: 40px; border-top: 1px solid {DIM}; '
        f'font: 400 11px {MONO}; color: {MUTED}">{"".join(labels)}</div><span></span></div>'
        "</div></div>"
    )


def official_timeline_html(run: OfficialRun) -> str:
    """The graded run over time, drawn on the page itself under FIG 0.1."""
    order = [record.task_id for record in run.records]
    rows = timeline_html(run.records, {}, len(order), 0.0, run.elapsed, order, min_axis_s=60)
    return (
        f'<div style="font: 400 12px {MONO}; color: {MUTED}; padding-bottom: 12px; '
        f'border-bottom: 1px solid {LINE}">FIG 0.2 · ONE ROW PER QUESTION</div>'
        f'<p style="margin: 16px 0; max-width: 68ch; font-size: 15px; color: {MUTED}">'
        "Four questions run at a time, and each mark on a bar is a tool call. The questions "
        "and answers are left out because other people are still taking the course.</p>"
        f"{rows}"
    )

"""The tool loop: one question in, one AnswerRecord out."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import anthropic

from quarry.answer import extract_final_answer, normalize_answer
from quarry.attachments import Attachment
from quarry.config import (
    BLOCKED_DOMAINS,
    EFFORT,
    MAX_MODEL_CALLS,
    MAX_TOKENS,
    MAX_TOOL_PAUSES,
    MODEL,
    TASK_DEADLINE_S,
)
from quarry.cost import cost_usd, usage_from_response
from quarry.models import AnswerRecord, Status, Task, ToolCall, Usage
from quarry.prompts import NUDGE_FINAL, SYSTEM_PROMPT, build_user_content
from quarry.tools import CLIENT_TOOLS, execute_client_tool

# Server tools run at Anthropic. The web tools may not open the blocked domains.
SERVER_TOOLS: list[dict[str, Any]] = [
    {"type": "web_search_20260318", "name": "web_search", "blocked_domains": list(BLOCKED_DOMAINS)},
    {"type": "web_fetch_20260318", "name": "web_fetch", "blocked_domains": list(BLOCKED_DOMAINS)},
    {"type": "code_execution_20260521", "name": "code_execution"},
]
# The tools and the prompt come first and never change, so with a cache mark behind them every
# question reads what the first one wrote. The mark that cache_control on the request sets
# moves with the conversation and covers only the question's own later calls.
CACHED_SYSTEM: list[dict[str, Any]] = [
    {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
]
# A refused request is retried by the API on the fallback model it picks.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Tool inputs stream eagerly, so the SDK can fail to parse one. Ask again this many times.
MAX_JSON_RETRIES = 2
SUMMARY_INPUT_CHARS = 80


EventKind = Literal["start", "tool", "answer", "error"]


@dataclass(frozen=True)
class AgentEvent:
    task_id: str
    kind: EventKind
    detail: str


EventSink = Callable[[AgentEvent], None]


def one_line(value: object, limit: int = SUMMARY_INPUT_CHARS) -> str:
    return " ".join(str(value)[:limit].split())


def _last_fallback(content: list[Any]) -> int:
    """Index of the last fallback block, or -1. Blocks before it came from a declined model."""
    return max((i for i, block in enumerate(content) if block.type == "fallback"), default=-1)


def _echo_content(content: list[Any]) -> list[Any]:
    """Assistant content in the form the API accepts back.

    Normally that is the content itself, unchanged. After a fallback in the middle of a
    turn, the part before the last fallback block may keep only its text, the server tool
    calls that have a result, and earlier fallback blocks. The declined model's thinking,
    its tool_use blocks and its unfinished server tool calls are left out. The fallback
    block stays where it was and everything after it goes back as it came.
    """
    boundary = _last_fallback(content)
    if boundary <= 0:
        return content
    finished = {block.tool_use_id for block in content if block.type.endswith("_tool_result")}

    def keep(block: Any) -> bool:  # noqa: ANN401
        if block.type == "server_tool_use":
            return block.id in finished
        return block.type in ("text", "fallback") or block.type.endswith("_tool_result")

    return [block for block in content[:boundary] if keep(block)] + content[boundary:]


def _from_code(block: Any) -> bool:  # noqa: ANN401
    """True for a tool call that a script in code execution made. Its caller is the code
    execution tool; a direct call from the model has the caller "direct" or none at all."""
    caller = getattr(block, "caller", None)
    return str(getattr(caller, "type", "direct")).startswith("code_execution")


def _failed_server_calls(content: list[Any]) -> set[str]:
    """Ids of the server tool calls whose result, in the same response, is an error."""
    return {
        block.tool_use_id
        for block in content
        if block.type.endswith("_tool_result")
        # An error result holds one error object; a search that worked holds a list.
        and str(getattr(getattr(block, "content", None), "type", "")).endswith("_error")
    }


def _answer_text(content: list[Any]) -> str:
    """The message text. Citations split one sentence into several text blocks, so
    neighbouring text blocks are joined as they are; a line break goes only where
    another kind of block sits between two of them."""
    parts: list[str] = []
    interrupted = False
    for block in content:
        if block.type != "text":
            interrupted = True
            continue
        if interrupted and parts:
            parts.append("\n")
        parts.append(block.text)
        interrupted = False
    return "".join(parts)


def _describe_error(exc: Exception) -> str:
    # Class name and HTTP status only: messages can carry request or response bodies.
    status = getattr(exc, "status_code", None) if isinstance(exc, anthropic.APIError) else None
    name = type(exc).__name__
    return f"{name} (status {status})" if status is not None else name


@dataclass
class TaskRun:
    """What one solve collects on the way: clock, usage, tool calls, events."""

    task: Task
    on_event: EventSink | None
    started_at: float
    start: float  # monotonic
    usage: Usage = field(default_factory=Usage)
    tool_calls: list[ToolCall] = field(default_factory=list)

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def emit(self, kind: EventKind, detail: str) -> None:
        if self.on_event is None:
            return
        try:
            self.on_event(AgentEvent(self.task.task_id, kind, detail))
        except Exception:
            pass  # a broken listener must not cost us the answer

    def tool(
        self, name: str, kind: Literal["server", "client"], tool_input: object, ok: bool
    ) -> None:
        summary = f"{name} {one_line(tool_input)}"
        self.tool_calls.append(ToolCall(name, kind, summary, ok=ok, at_s=self.elapsed()))
        self.emit("tool", summary)

    def finish(self, status: Status, answer: str = "", error: str | None = None) -> AnswerRecord:
        if status == "ok":
            self.emit("answer", answer)
        else:
            self.emit("error", f"{status}: {error}" if error else status)
        return AnswerRecord(
            task_id=self.task.task_id,
            question=self.task.question,
            answer=answer,
            status=status,
            tool_calls=self.tool_calls,
            usage=self.usage,
            cost_usd=cost_usd(self.usage),
            duration_s=self.elapsed(),
            error=error,
            started_at=self.started_at,
        )


class QuarryAgent:
    def __init__(
        self,
        client: anthropic.Anthropic,
        *,
        max_model_calls: int = MAX_MODEL_CALLS,
        max_tool_pauses: int = MAX_TOOL_PAUSES,
        deadline_s: float = TASK_DEADLINE_S,
    ) -> None:
        self.client = client
        self.max_model_calls = max_model_calls
        self.max_tool_pauses = max_tool_pauses
        self.deadline_s = deadline_s

    def solve(
        self, task: Task, attachment: Attachment, on_event: EventSink | None = None
    ) -> AnswerRecord:
        """Answer one task. Never raises: every failure comes back as a record."""
        run = TaskRun(task, on_event, started_at=time.time(), start=time.monotonic())
        run.emit("start", one_line(task.question))
        try:
            return self._loop(task, attachment, run)
        except Exception as exc:
            return run.finish("error", error=_describe_error(exc))

    def _loop(self, task: Task, attachment: Attachment, run: TaskRun) -> AnswerRecord:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": build_user_content(task, attachment)}
        ]
        tools = SERVER_TOOLS + [tool.definition() for tool in CLIENT_TOOLS.values()]
        container_id: str | None = None
        nudged = False
        calls = 0
        # A script that calls a tool pauses, and the request that brings it the result only
        # lets it run on. Those requests are counted here, not as model calls.
        pauses = 0
        resuming = False  # the next request answers a paused script
        json_failures = 0

        while True:
            if resuming and pauses >= self.max_tool_pauses:
                return run.finish("no_answer", error="max_tool_pauses")
            if not resuming and calls >= self.max_model_calls:
                return run.finish("no_answer", error="max_model_calls")
            if run.elapsed() > self.deadline_s:
                return run.finish("timeout")

            params: dict[str, Any] = {
                "model": MODEL,
                "max_tokens": MAX_TOKENS,
                "system": CACHED_SYSTEM,
                "messages": messages,
                "tools": tools,
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": EFFORT},
                "cache_control": {"type": "ephemeral"},
                "betas": [FALLBACK_BETA],
                "fallbacks": "default",
            }
            if container_id is not None:
                # Same container on every later call, or files written so far are gone.
                params["container"] = container_id

            if resuming:
                pauses += 1
            else:
                calls += 1
            try:
                with self.client.beta.messages.stream(**params) as stream:
                    resp = stream.get_final_message()
            except ValueError:
                # The SDK could not parse a streamed tool input. Nothing was added to the
                # history, so send the same request again; it counts like the one that
                # failed. API errors are not ValueError.
                json_failures += 1
                if json_failures > MAX_JSON_RETRIES:
                    raise
                continue
            json_failures = 0
            resuming = False

            run.usage.add(usage_from_response(resp.usage))
            failed = _failed_server_calls(resp.content)
            for block in resp.content:
                if block.type == "server_tool_use":
                    # A result that only arrives in a later response is not looked up again.
                    run.tool(block.name, "server", block.input, ok=block.id not in failed)
            if resp.container is not None:
                container_id = resp.container.id

            # History is append-only: assistant content goes back as it came, thinking,
            # server tool blocks and the caller of every tool call included. Only a
            # fallback turn is trimmed first.
            echo = _echo_content(resp.content)
            assistant = {"role": "assistant", "content": echo}
            stop = resp.stop_reason

            if stop == "refusal":
                # Still refused after the fallback. Any partial content is not an answer.
                return run.finish("refusal")

            if stop == "pause_turn":
                # A long server tool turn: send it back as it is and the API resumes.
                messages.append(assistant)
                continue

            # A tool call from before a fallback belongs to the declined attempt: never run it.
            current = resp.content[_last_fallback(resp.content) + 1 :]
            tool_uses = [block for block in current if block.type == "tool_use"]
            if stop == "tool_use" and tool_uses:
                messages.append(assistant)
                results: list[dict[str, Any]] = []
                for block in tool_uses:
                    content, is_error = execute_client_tool(
                        block.name, block.input, from_code=_from_code(block)
                    )
                    run.tool(block.name, "client", block.input, ok=not is_error)
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": content,
                            "is_error": is_error,
                        }
                    )
                # Every result in one user message, in the order the calls were made, and
                # nothing else in it: a paused script accepts only tool results.
                messages.append({"role": "user", "content": results})
                # Only when the script made every call does the model not get a turn.
                resuming = all(_from_code(block) for block in tool_uses)
                continue

            # end_turn, max_tokens and the rest: look for the answer line.
            raw = extract_final_answer(_answer_text(resp.content))
            answer = normalize_answer(raw) if raw else ""
            if answer:
                return run.finish("ok", answer=answer)
            if stop == "max_tokens" or nudged:
                # A message cut off by max_tokens is never sent back.
                return run.finish("no_answer")
            if echo:
                messages.append(assistant)
            messages.append({"role": "user", "content": NUDGE_FINAL})
            nudged = True

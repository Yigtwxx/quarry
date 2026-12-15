"""Client tools: run on our side, called from the agent loop."""

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from quarry.config import TOOL_DEADLINE_S
from quarry.tools.chess_tool import DESCRIPTION as CHESS_DESCRIPTION
from quarry.tools.chess_tool import ChessInput, run_chess
from quarry.tools.errors import ToolError
from quarry.tools.web import (
    OPEN_URL_DESCRIPTION,
    TOTAL_TIMEOUT_S,
    OpenUrlInput,
    run_open_url,
    run_open_url_from_code,
)
from quarry.tools.youtube import (
    FRAMES_DESCRIPTION,
    TRANSCRIPT_DESCRIPTION,
    FramesInput,
    TranscriptInput,
    extract_video_id,
    run_frames,
    run_transcript,
)

__all__ = ["CLIENT_TOOLS", "ClientTool", "execute_client_tool", "extract_video_id"]

# The caller to allow for calls from code. The code_execution_20260521 tool runs them too.
CODE_CALLER = "code_execution_20260120"


@dataclass(frozen=True)
class ClientTool:
    name: str
    description: str
    input_model: type[BaseModel]
    run: Callable[[BaseModel], list[dict[str, Any]]]
    # Set for a tool that scripts in code execution may call. Its result goes to the
    # script, not into the context, and must be text only.
    run_from_code: Callable[[BaseModel], list[dict[str, Any]]] | None = None
    deadline_s: float | None = None  # a limit of its own, below the common one

    def definition(self) -> dict[str, Any]:
        definition: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_model.model_json_schema(),
            "eager_input_streaming": True,
        }
        if self.run_from_code is not None:
            definition["allowed_callers"] = [CODE_CALLER]
        return definition


CLIENT_TOOLS: dict[str, ClientTool] = {
    "chess_best_move": ClientTool("chess_best_move", CHESS_DESCRIPTION, ChessInput, run_chess),
    "youtube_transcript": ClientTool(
        "youtube_transcript", TRANSCRIPT_DESCRIPTION, TranscriptInput, run_transcript
    ),
    "youtube_frames": ClientTool("youtube_frames", FRAMES_DESCRIPTION, FramesInput, run_frames),
    "open_url": ClientTool(
        "open_url",
        OPEN_URL_DESCRIPTION,
        OpenUrlInput,
        run_open_url,
        run_from_code=run_open_url_from_code,
        deadline_s=TOTAL_TIMEOUT_S,
    ),
}


def _error(message: str) -> tuple[list[dict[str, Any]], bool]:
    return [{"type": "text", "text": message}], True


def _run_within(
    tool: ClientTool,
    run: Callable[[BaseModel], list[dict[str, Any]]],
    args: BaseModel,
    deadline_s: float,
) -> list[dict[str, Any]]:
    """Run the tool on a thread of its own and stop waiting for it after deadline_s."""
    outcome: queue.SimpleQueue[tuple[list[dict[str, Any]], BaseException | None]] = (
        queue.SimpleQueue()
    )

    def work() -> None:
        try:
            outcome.put((run(args), None))
        except BaseException as exc:  # handed to the caller, who decides what to do with it
            outcome.put(([], exc))

    # A thread cannot be stopped from outside, so one that hangs is left behind. As a
    # daemon it does not keep the process from exiting; a pool's threads are joined at exit.
    threading.Thread(target=work, name=f"quarry-{tool.name}", daemon=True).start()
    try:
        content, error = outcome.get(timeout=deadline_s)
    except queue.Empty:
        raise ToolError(f"{tool.name} took longer than {deadline_s:g} s") from None
    if error is not None:
        raise error
    return content


def execute_client_tool(
    name: str,
    raw_input: dict[str, Any],
    *,
    from_code: bool = False,
    deadline_s: float = TOOL_DEADLINE_S,
) -> tuple[list[dict[str, Any]], bool]:
    """Run a client tool. Never raises: every failure becomes (text, True).

    from_code says the call came from a script in code execution, not from the model.
    """
    tool = CLIENT_TOOLS.get(name)
    if tool is None:
        return _error(f"unknown tool: {name}")
    try:
        args = tool.input_model.model_validate(raw_input)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()
        )
        return _error(f"invalid input ({problems})")
    run = tool.run_from_code if from_code and tool.run_from_code is not None else tool.run
    if tool.deadline_s is not None:
        deadline_s = min(deadline_s, tool.deadline_s)
    try:
        return _run_within(tool, run, args, deadline_s), False
    except ToolError as exc:
        return _error(str(exc))
    except Exception as exc:
        # class name only: messages may carry raw HTTP bodies
        return _error(f"{tool.name} failed ({type(exc).__name__})")

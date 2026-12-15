"""quarry's task on smolagents: a CodeAgent that calls Claude through LiteLLM."""

import time
from collections.abc import Callable
from functools import partial
from typing import Any

from smolagents import ActionStep, CodeAgent, LiteLLMModel, LogLevel, Tool
from smolagents.models import ChatMessage, Model
from smolagents.utils import AgentError, AgentGenerationError

from quarry.agent import EventSink, TaskRun, one_line
from quarry.answer import normalize_answer
from quarry.config import (
    EFFORT,
    MAX_MODEL_CALLS,
    MAX_TOKENS,
    MODEL,
    TASK_DEADLINE_S,
    TOOL_DEADLINE_S,
)
from quarry.models import AnswerRecord, Task, Usage
from quarry.prompts import ANSWER_RULES, DATED_PAGES, WORKING_RULES
from quarry_smol.files import VARIABLE, SmolAttachment
from quarry_smol.tools import FETCH_ERROR, SharedTool, make_tools

INSTRUCTIONS = f"""\
You are a careful research agent answering one question from the GAIA benchmark.

How to work:
- Find the answer from primary sources. Use web_search to locate pages and visit_webpage to read them.
- For a URL you build yourself (an API query, a data file, an archived copy, an old page version), call open_url(url=url). It returns a dict with status, url, content_type, truncated and text. Parse and count in code and print only what you need.
{DATED_PAGES}
- Use Python for counting, arithmetic, dates and tables, the text of an attached file included. Run attached Python code instead of simulating it.
{WORKING_RULES}

Answer format (graded by exact match):
- Call final_answer with one string: final_answer("<answer>")
{ANSWER_RULES}"""  # noqa: E501

# What the agent's own code may import on top of the framework's safe list. The code runs on
# this machine: nothing here opens files or URLs.
EXTRA_IMPORTS = ["csv", "json"]

# One cache mark on the system prompt, one on the newest message.
CACHE_POINTS = [{"location": "message", "role": "system"}, {"location": "message", "index": -1}]

MakeModel = Callable[[Usage], Model]


class RefusalError(Exception):
    """Claude declined the request."""


class ClaudeModel(LiteLLMModel):
    """LiteLLMModel with quarry's settings. Adds what every call used to usage: the
    framework's own count does not tell cached tokens apart, and they cost less."""

    def __init__(self, usage: Usage) -> None:
        super().__init__(
            model_id=f"anthropic/{MODEL}",
            max_tokens=MAX_TOKENS,
            reasoning_effort=EFFORT,
            cache_control_injection_points=CACHE_POINTS,
            timeout=600.0,
            num_retries=4,
        )
        self.usage = usage

    def generate(self, *args: Any, **kwargs: Any) -> ChatMessage:  # noqa: ANN401
        message = super().generate(*args, **kwargs)
        used = message.raw.usage
        read = getattr(used, "cache_read_input_tokens", None) or 0
        written = getattr(used, "cache_creation_input_tokens", None) or 0
        self.usage.add(
            Usage(
                input_tokens=used.prompt_tokens - read - written,
                output_tokens=used.completion_tokens,
                cache_read_input_tokens=read,
                cache_creation_input_tokens=written,
            )
        )
        if message.raw.choices[0].finish_reason == "content_filter":
            raise RefusalError
        return message


def _answer_text(output: object) -> str:
    if output is None:
        return ""
    if isinstance(output, list | tuple):
        return ", ".join(str(item) for item in output)
    return str(output)


def _record_calls(tool: Tool, run: TaskRun) -> Tool:
    """Note every call of the tool in the run, like quarry does."""
    forward = tool.forward

    def recorded(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        ok = False
        try:
            result = forward(*args, **kwargs)
            # The framework's page tool reports a failure as text instead of raising.
            ok = not (isinstance(result, str) and result.startswith(FETCH_ERROR))
            return result
        finally:
            run.tool(tool.name, "client", dict(zip(tool.inputs, args, strict=False)) | kwargs, ok)

    tool.forward = recorded
    return tool


def _show_images(step: ActionStep, agent: CodeAgent, *, tools: list[SharedTool]) -> None:
    """Attach the images the step's tools collected, so the next model call sees them."""
    for tool in tools:
        if tool.images:
            step.observations_images = [*(step.observations_images or []), *tool.images]
            tool.images = []


class SmolAgent:
    def __init__(
        self,
        make_model: MakeModel = ClaudeModel,
        *,
        max_steps: int = MAX_MODEL_CALLS,
        deadline_s: float = TASK_DEADLINE_S,
    ) -> None:
        self.make_model = make_model
        self.max_steps = max_steps
        self.deadline_s = deadline_s

    def solve(
        self,
        task: Task,
        attachment: SmolAttachment | None = None,
        on_event: EventSink | None = None,
    ) -> AnswerRecord:
        """Answer one task. Never raises: every failure comes back as a record."""
        run = TaskRun(task, on_event, started_at=time.time(), start=time.monotonic())
        run.emit("start", one_line(task.question))
        try:
            return self._run(task, attachment or SmolAttachment(), run)
        except RefusalError:
            return run.finish("refusal")
        except AgentGenerationError as exc:
            # The framework wraps the cause and copies its message, which is not kept.
            if isinstance(exc.__cause__, RefusalError):
                return run.finish("refusal")
            return run.finish("error", error=type(exc.__cause__ or exc).__name__)
        except AgentError as exc:
            if run.elapsed() > self.deadline_s:
                return run.finish("timeout")
            return run.finish("error", error=type(exc).__name__)
        except Exception as exc:
            return run.finish("error", error=type(exc).__name__)

    def _run(self, task: Task, attachment: SmolAttachment, run: TaskRun) -> AnswerRecord:
        tools = [_record_calls(tool, run) for tool in make_tools()]
        shared = [tool for tool in tools if isinstance(tool, SharedTool)]

        def stop_when_late(step: ActionStep, agent: CodeAgent) -> None:
            if run.elapsed() > self.deadline_s:
                agent.interrupt()  # takes effect before the next step

        agent = CodeAgent(
            tools=tools,
            model=self.make_model(run.usage),
            instructions=INSTRUCTIONS,
            additional_authorized_imports=EXTRA_IMPORTS,
            executor_kwargs={"timeout_seconds": int(TOOL_DEADLINE_S)},
            step_callbacks=[partial(_show_images, tools=shared), stop_when_late],
            max_steps=self.max_steps,
            verbosity_level=LogLevel.OFF,
            return_full_result=True,
        )
        if attachment.content is not None:
            agent.state[VARIABLE] = attachment.content
        question = f"Question:\n{task.question}"
        prompt = f"{attachment.text}\n\n{question}" if attachment.text else question
        result = agent.run(prompt, images=attachment.images or None)
        if result.state != "success":
            return run.finish("no_answer", error="max_steps")
        answer = normalize_answer(_answer_text(result.output))
        return run.finish("ok", answer=answer) if answer else run.finish("no_answer")

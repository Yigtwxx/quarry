"""Fake Messages API objects for agent tests. No network, no API key."""

from types import SimpleNamespace, TracebackType
from typing import Any


def text(t: str, citations: list[Any] | None = None) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=t, citations=citations)


def tool_use(
    id: str, name: str, input: dict[str, Any], *, caller: SimpleNamespace | None = None
) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input, caller=caller)


def code_caller(
    tool_id: str = "srvtoolu_code", type: str = "code_execution_20260120"
) -> SimpleNamespace:
    """The caller of a tool call that a running script made."""
    return SimpleNamespace(type=type, tool_id=tool_id)


def direct_caller() -> SimpleNamespace:
    return SimpleNamespace(type="direct")


def server_tool_use(name: str, input: dict[str, Any], *, id: str | None = None) -> SimpleNamespace:
    block_id = id or f"srvtoolu_{name}"
    return SimpleNamespace(type="server_tool_use", id=block_id, name=name, input=input)


def server_tool_result(
    tool_use_id: str, kind: str = "web_search_tool_result", *, error: str | None = None
) -> SimpleNamespace:
    """A server tool result. With an error code its content is the tool's error object."""
    content: Any = []
    if error is not None:
        content = SimpleNamespace(type=f"{kind}_error", error_code=error)
    return SimpleNamespace(type=kind, tool_use_id=tool_use_id, content=content)


def thinking(signature: str = "sig") -> SimpleNamespace:
    return SimpleNamespace(type="thinking", thinking="", signature=signature)


def fallback(declined: str = "claude-opus-5-5", served: str = "claude-opus-5") -> SimpleNamespace:
    """The marker the API puts where a fallback model took over from a declined one."""
    return SimpleNamespace(
        type="fallback", from_=SimpleNamespace(model=declined), to=SimpleNamespace(model=served)
    )


def msg(
    stop_reason: str,
    *blocks: SimpleNamespace,
    container_id: str | None = None,
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    container = SimpleNamespace(id=container_id) if container_id else None
    return SimpleNamespace(
        stop_reason=stop_reason, content=list(blocks), container=container, usage=usage
    )


class _FakeStream:
    def __init__(self, item: Any) -> None:  # noqa: ANN401
        self._item = item

    def __enter__(self) -> "_FakeStream":
        if isinstance(self._item, Exception):
            raise self._item
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def get_final_message(self) -> SimpleNamespace:
        return self._item


class FakeClient:
    """Stands in for anthropic.Anthropic: client.beta.messages.stream(**params).

    Each call returns the next scripted message. A scripted exception is raised instead.
    """

    def __init__(self, scripted: list[Any]) -> None:
        self._scripted = list(scripted)
        self.calls: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **params: Any) -> _FakeStream:  # noqa: ANN401
        # The loop keeps appending to its message list, so keep a snapshot of this call.
        self.calls.append({**params, "messages": list(params["messages"])})
        if not self._scripted:
            raise AssertionError("FakeClient has no scripted response left")
        return _FakeStream(self._scripted.pop(0))

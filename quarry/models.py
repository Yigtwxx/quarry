from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Status = Literal["ok", "no_answer", "refusal", "timeout", "error"]


@dataclass(frozen=True)
class Task:
    task_id: str
    question: str
    file_name: str = ""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    web_search_requests: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_input_tokens += other.cache_read_input_tokens
        self.cache_creation_input_tokens += other.cache_creation_input_tokens
        self.web_search_requests += other.web_search_requests


@dataclass
class ToolCall:
    name: str
    kind: Literal["server", "client"]
    summary: str
    ok: bool = True
    at_s: float = 0.0  # seconds since the task started


@dataclass
class AnswerRecord:
    task_id: str
    question: str
    answer: str
    status: Status
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    duration_s: float = 0.0
    error: str | None = None
    started_at: float = 0.0  # time.time() when solving began

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "AnswerRecord":
        fields = dict(data)
        fields["tool_calls"] = [ToolCall(**c) for c in data.get("tool_calls", [])]
        fields["usage"] = Usage(**data.get("usage", {}))
        return cls(**fields)


@dataclass(frozen=True)
class SubmitResult:
    score: float
    correct_count: int
    total_attempted: int
    message: str

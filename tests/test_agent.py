from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types.beta import (
    BetaDirectCaller,
    BetaServerToolCaller,
    BetaServerToolCaller20260120,
    BetaToolUseBlock,
)
from fakes import (
    FakeClient,
    code_caller,
    direct_caller,
    fallback,
    msg,
    server_tool_result,
    server_tool_use,
    text,
    thinking,
    tool_use,
)

from quarry.agent import SERVER_TOOLS, AgentEvent, QuarryAgent
from quarry.attachments import Attachment
from quarry.config import BLOCKED_DOMAINS, MAX_MODEL_CALLS, MAX_TOOL_PAUSES
from quarry.models import AnswerRecord, Task, Usage
from quarry.prompts import NUDGE_FINAL, SYSTEM_PROMPT, build_user_content
from quarry.tools import CLIENT_TOOLS

TASK = Task(task_id="t1", question="What is the capital of France?")
NO_FILE = Attachment(blocks=[], note="")
MATE_FEN = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def solve(client: FakeClient, **kwargs: Any) -> AnswerRecord:  # noqa: ANN401
    return QuarryAgent(client, **kwargs).solve(TASK, NO_FILE)


def tool_results(message: dict[str, Any]) -> list[dict[str, Any]]:
    return [block for block in message["content"] if block["type"] == "tool_result"]


# --- prompts -----------------------------------------------------------------


def test_build_user_content_puts_note_before_question() -> None:
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}
    content = build_user_content(TASK, Attachment(blocks=[image], note="The image is above."))
    assert content == [
        image,
        {"type": "text", "text": f"The image is above.\n\nQuestion:\n{TASK.question}"},
    ]


def test_build_user_content_without_note_has_no_blank_line() -> None:
    assert build_user_content(TASK, NO_FILE) == [
        {"type": "text", "text": f"Question:\n{TASK.question}"}
    ]


def test_system_prompt_forbids_answer_lookup_and_names_the_marker() -> None:
    assert "never look up GAIA answer keys" in SYSTEM_PROMPT
    assert "FINAL ANSWER: <answer>" in SYSTEM_PROMPT
    assert NUDGE_FINAL.endswith("FINAL ANSWER: <answer>")


def test_system_prompt_says_when_to_use_web_fetch_and_when_open_url() -> None:
    assert "web_fetch" in SYSTEM_PROMPT
    assert "open_url" in SYSTEM_PROMPT
    assert "code_execution" in SYSTEM_PROMPT
    # How a script calls the tool: an async function, one dict in, a JSON string out.
    assert 'json.loads(await open_url({"url": url}))' in SYSTEM_PROMPT
    for built in ("API query", "data file", "archived copy", "old page version"):
        assert built in SYSTEM_PROMPT
    assert "print only what you need" in SYSTEM_PROMPT


def test_system_prompt_gives_the_wikipedia_revision_recipe() -> None:
    assert "MediaWiki API" in SYSTEM_PROMPT
    assert "action=query&prop=revisions" in SYSTEM_PROMPT
    for parameter in ("rvlimit=1", "rvdir=older", "rvstart=<ISO time>"):
        assert parameter in SYSTEM_PROMPT
    assert "action=parse&oldid=<id>" in SYSTEM_PROMPT
    assert "prop=text" in SYSTEM_PROMPT
    assert "wikitext" in SYSTEM_PROMPT


def test_system_prompt_no_longer_sends_web_fetch_to_old_revisions() -> None:
    assert "page history" not in SYSTEM_PROMPT
    assert "oldid URL" not in SYSTEM_PROMPT
    assert "index.php" not in SYSTEM_PROMPT


# --- the loop ----------------------------------------------------------------


def test_answers_from_final_answer_line() -> None:
    client = FakeClient([msg("end_turn", text("work\nFINAL ANSWER: Paris."))])
    record = solve(client)
    assert record.answer == "Paris"
    assert record.status == "ok"
    assert record.task_id == "t1"
    assert record.question == TASK.question
    assert record.error is None
    assert len(client.calls) == 1


def test_request_params() -> None:
    client = FakeClient([msg("end_turn", text("FINAL ANSWER: Paris"))])
    solve(client)
    params = client.calls[0]
    assert params["model"] == "claude-opus-5-5"
    assert params["max_tokens"] == 32_000
    assert params["output_config"] == {"effort": "high"}
    assert params["thinking"] == {"type": "adaptive"}
    assert params["cache_control"] == {"type": "ephemeral"}
    assert params["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in params["betas"]
    # A cache mark of its own: the tools and the prompt are the same for every question, and
    # the automatic mark sits behind the question, where no other request can read it.
    assert params["system"] == [
        {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
    ]
    assert "tool_choice" not in params
    assert "container" not in params
    assert params["messages"] == [{"role": "user", "content": build_user_content(TASK, NO_FILE)}]

    server = [tool for tool in params["tools"] if "type" in tool]
    assert {tool["type"] for tool in server} == {
        "web_search_20260318",
        "web_fetch_20260318",
        "code_execution_20260521",
    }
    by_name = {tool["name"]: tool for tool in params["tools"]}
    assert by_name["web_search"]["blocked_domains"] == BLOCKED_DOMAINS
    assert by_name["web_fetch"]["blocked_domains"] == BLOCKED_DOMAINS
    # The Hub, its short links, and the Spaces where other people's agents run.
    assert set(BLOCKED_DOMAINS) == {"huggingface.co", "hf.co", "hf.space"}
    assert "blocked_domains" not in by_name["code_execution"]
    assert set(CLIENT_TOOLS) <= set(by_name)
    assert params["tools"][: len(SERVER_TOOLS)] == SERVER_TOOLS
    # Only open_url may be called from a script, and it is not a strict tool.
    assert by_name["open_url"]["allowed_callers"] == ["code_execution_20260120"]
    assert [t["name"] for t in params["tools"] if "allowed_callers" in t] == ["open_url"]
    assert "strict" not in by_name["open_url"]


def test_runs_client_tool_and_continues() -> None:
    client = FakeClient(
        [
            msg("tool_use", tool_use("tu1", "chess_best_move", {"fen": "bad"})),
            msg("end_turn", text("FINAL ANSWER: e4")),
        ]
    )
    record = solve(client)

    assert len(client.calls) == 2
    messages = client.calls[1]["messages"]
    assert messages[-2]["role"] == "assistant"
    assert messages[-1]["role"] == "user"
    (result,) = tool_results(messages[-1])
    assert result["tool_use_id"] == "tu1"
    assert result["is_error"] is True

    (call,) = record.tool_calls
    assert call.kind == "client"
    assert call.name == "chess_best_move"
    assert call.ok is False
    assert record.answer == "e4"
    assert record.status == "ok"


def test_client_tool_exception_becomes_error_result(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_: object) -> list[dict[str, Any]]:
        raise RuntimeError("stockfish is missing")

    tool = CLIENT_TOOLS["chess_best_move"]
    monkeypatch.setitem(
        CLIENT_TOOLS,
        "chess_best_move",
        type(tool)(tool.name, tool.description, tool.input_model, boom),
    )
    client = FakeClient(
        [
            msg("tool_use", tool_use("tu1", "chess_best_move", {"fen": MATE_FEN})),
            msg("end_turn", text("FINAL ANSWER: Rd8#")),
        ]
    )
    record = solve(client)

    (result,) = tool_results(client.calls[1]["messages"][-1])
    assert result["is_error"] is True
    assert "stockfish is missing" not in str(result["content"])
    assert record.tool_calls[0].ok is False
    assert record.answer == "Rd8#"
    assert record.status == "ok"


def test_all_tool_results_go_back_in_one_user_message() -> None:
    client = FakeClient(
        [
            msg(
                "tool_use",
                text("two calls"),
                tool_use("tu1", "chess_best_move", {"fen": "bad"}),
                tool_use("tu2", "no_such_tool", {}),
            ),
            msg("end_turn", text("FINAL ANSWER: e4")),
        ]
    )
    record = solve(client)

    messages = client.calls[1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert [r["tool_use_id"] for r in tool_results(messages[-1])] == ["tu1", "tu2"]
    assert [c.name for c in record.tool_calls] == ["chess_best_move", "no_such_tool"]


def test_assistant_content_goes_back_unchanged() -> None:
    first = msg(
        "tool_use",
        thinking(),
        server_tool_use("web_search", {"query": "x"}),
        tool_use("tu1", "chess_best_move", {"fen": "bad"}),
    )
    client = FakeClient([first, msg("end_turn", text("FINAL ANSWER: e4"))])
    solve(client)
    assert client.calls[1]["messages"][1] == {"role": "assistant", "content": first.content}
    assert client.calls[1]["messages"][1]["content"] is first.content


def test_pause_turn_resends_with_container() -> None:
    client = FakeClient(
        [
            msg("pause_turn", server_tool_use("web_search", {"query": "x"}), container_id="c1"),
            msg("end_turn", text("FINAL ANSWER: 7")),
        ]
    )
    record = solve(client)

    assert len(client.calls) == 2
    assert "container" not in client.calls[0]
    assert client.calls[1]["container"] == "c1"
    assert client.calls[1]["messages"][-1]["role"] == "assistant"
    assert len(client.calls[1]["messages"]) == 2
    assert record.answer == "7"
    (call,) = record.tool_calls
    assert (call.kind, call.name, call.ok) == ("server", "web_search", True)


def test_container_id_is_kept_when_a_later_response_has_none() -> None:
    client = FakeClient(
        [
            msg("pause_turn", server_tool_use("code_execution", {}), container_id="c1"),
            msg("pause_turn", server_tool_use("code_execution", {})),
            msg("end_turn", text("FINAL ANSWER: 7")),
        ]
    )
    solve(client)
    assert client.calls[2]["container"] == "c1"


def test_nudges_once_when_no_marker() -> None:
    client = FakeClient(
        [msg("end_turn", text("I think 5")), msg("end_turn", text("FINAL ANSWER: 5"))]
    )
    record = solve(client)

    assert record.answer == "5"
    assert record.status == "ok"
    messages = client.calls[1]["messages"]
    assert messages[-1] == {"role": "user", "content": NUDGE_FINAL}
    assert messages[-2]["role"] == "assistant"


def test_no_answer_after_one_nudge() -> None:
    client = FakeClient([msg("end_turn", text("I think 5")), msg("end_turn", text("Still 5"))])
    record = solve(client)
    assert record.status == "no_answer"
    assert record.answer == ""
    assert len(client.calls) == 2


def test_max_tokens_without_marker_is_not_nudged() -> None:
    client = FakeClient([msg("max_tokens", text("a very long answer that was cut"))])
    record = solve(client)
    assert record.status == "no_answer"
    assert record.answer == ""
    assert len(client.calls) == 1


def test_max_tokens_does_not_run_truncated_tool_calls() -> None:
    client = FakeClient([msg("max_tokens", tool_use("tu1", "chess_best_move", {"fen": MATE_FEN}))])
    record = solve(client)
    assert record.status == "no_answer"
    assert record.tool_calls == []


def test_empty_normalized_answer_gets_the_nudge() -> None:
    client = FakeClient(
        [msg("end_turn", text("FINAL ANSWER: .")), msg("end_turn", text("FINAL ANSWER: 4"))]
    )
    record = solve(client)
    assert record.status == "ok"
    assert record.answer == "4"
    assert client.calls[1]["messages"][-1] == {"role": "user", "content": NUDGE_FINAL}


def test_tool_use_stop_without_client_block_reads_the_answer() -> None:
    client = FakeClient([msg("tool_use", text("FINAL ANSWER: 9"))])
    record = solve(client)
    assert record.status == "ok"
    assert record.answer == "9"
    assert len(client.calls) == 1


def test_nudge_skips_an_empty_assistant_message() -> None:
    client = FakeClient([msg("end_turn"), msg("end_turn", text("FINAL ANSWER: 5"))])
    record = solve(client)
    assert record.answer == "5"
    messages = client.calls[1]["messages"]
    assert [m["role"] for m in messages] == ["user", "user"]
    assert messages[-1] == {"role": "user", "content": NUDGE_FINAL}


# --- text split into several blocks (citations) --------------------------------


@pytest.mark.parametrize(
    ("pieces", "expected"),
    [
        (["FINAL ANSWER: ", "Shannon", ", ", "Turing"], "Shannon, Turing"),
        (["FINAL ANSWER: Saint ", "Petersburg"], "Saint Petersburg"),
        (["I checked two sources.\nFINAL ", "ANSWER: 12"], "12"),
    ],
)
def test_adjacent_text_blocks_are_joined_without_a_break(pieces: list[str], expected: str) -> None:
    cited = [SimpleNamespace(type="web_search_result_location", cited_text="x")]
    blocks = [text(piece, citations=cited if i % 2 else None) for i, piece in enumerate(pieces)]
    record = solve(FakeClient([msg("end_turn", *blocks)]))
    assert record.status == "ok"
    assert record.answer == expected


def test_text_blocks_around_another_block_are_separate_lines() -> None:
    client = FakeClient(
        [
            msg(
                "end_turn",
                text("FINAL ANSWER: 3"),
                server_tool_use("web_search", {"query": "x"}, id="s1"),
                server_tool_result("s1"),
                text("Checked once more."),
            )
        ]
    )
    assert solve(client).answer == "3"


# --- fallback turns ------------------------------------------------------------


def test_fallback_answer_ignores_the_declined_tool_call() -> None:
    client = FakeClient(
        [
            msg(
                "end_turn",
                thinking(),
                tool_use("old", "chess_best_move", {"fen": MATE_FEN}),
                fallback(),
                text("FINAL ANSWER: 3"),
            )
        ]
    )
    record = solve(client)
    assert record.status == "ok"
    assert record.answer == "3"
    assert record.tool_calls == []
    assert len(client.calls) == 1


def test_fallback_history_drops_declined_thinking_and_tool_use() -> None:
    marker = fallback()
    reply = text("I think 3")
    client = FakeClient(
        [
            msg(
                "end_turn",
                thinking(),
                tool_use("old", "chess_best_move", {"fen": MATE_FEN}),
                marker,
                reply,
            ),
            msg("end_turn", text("FINAL ANSWER: 3")),
        ]
    )
    record = solve(client)

    assert record.answer == "3"
    assert record.tool_calls == []
    messages = client.calls[1]["messages"]
    assert messages[1] == {"role": "assistant", "content": [marker, reply]}
    assert messages[2] == {"role": "user", "content": NUDGE_FINAL}


def test_fallback_tool_use_runs_only_calls_after_the_boundary() -> None:
    marker = fallback()
    new_call = tool_use("new", "chess_best_move", {"fen": "bad"})
    kept_thinking = thinking("after")
    client = FakeClient(
        [
            msg(
                "tool_use",
                thinking("before"),
                tool_use("old", "chess_best_move", {"fen": MATE_FEN}),
                marker,
                kept_thinking,
                new_call,
            ),
            msg("end_turn", text("FINAL ANSWER: e4")),
        ]
    )
    record = solve(client)

    messages = client.calls[1]["messages"]
    assert messages[1]["content"] == [marker, kept_thinking, new_call]
    assert [r["tool_use_id"] for r in tool_results(messages[2])] == ["new"]
    assert [c.summary for c in record.tool_calls] == ["chess_best_move {'fen': 'bad'}"]
    assert record.answer == "e4"


def test_fallback_tool_use_before_the_boundary_only_is_not_run() -> None:
    client = FakeClient(
        [
            msg(
                "tool_use",
                tool_use("old", "chess_best_move", {"fen": MATE_FEN}),
                fallback(),
                text("FINAL ANSWER: 2"),
            )
        ]
    )
    record = solve(client)
    assert record.answer == "2"
    assert record.tool_calls == []


def test_fallback_pause_turn_keeps_the_marker_and_paired_server_blocks() -> None:
    partial = text("partial")
    paired_use = server_tool_use("web_search", {"query": "b"}, id="s2")
    paired_result = server_tool_result("s2")
    marker = fallback()
    after_thinking = thinking("after")
    after_use = server_tool_use("web_fetch", {"url": "https://example.com"}, id="s3")
    client = FakeClient(
        [
            msg(
                "pause_turn",
                thinking("before"),
                SimpleNamespace(type="redacted_thinking", data="x"),
                server_tool_use("web_search", {"query": "a"}, id="s1"),  # no result: dropped
                partial,
                paired_use,
                paired_result,
                SimpleNamespace(type="some_new_internal_block"),
                marker,
                after_thinking,
                after_use,
            ),
            msg("end_turn", text("FINAL ANSWER: 7")),
        ]
    )
    record = solve(client)

    assert client.calls[1]["messages"][1] == {
        "role": "assistant",
        "content": [partial, paired_use, paired_result, marker, after_thinking, after_use],
    }
    assert record.answer == "7"
    assert len(record.tool_calls) == 3


def test_fallback_only_the_last_marker_is_the_boundary() -> None:
    start = text("start")
    first, second = fallback(), fallback("claude-opus-5", "claude-opus-4-8")
    end = text("no marker yet")
    client = FakeClient(
        [
            msg("end_turn", start, first, thinking("between"), second, end),
            msg("end_turn", text("FINAL ANSWER: 1")),
        ]
    )
    solve(client)
    assert client.calls[1]["messages"][1]["content"] == [start, first, second, end]


def test_fallback_before_any_output_is_echoed_unchanged() -> None:
    first = msg("pause_turn", fallback(), thinking(), server_tool_use("web_search", {"query": "x"}))
    client = FakeClient([first, msg("end_turn", text("FINAL ANSWER: 1"))])
    solve(client)
    assert client.calls[1]["messages"][1]["content"] is first.content


def test_refusal_returns_status() -> None:
    record = solve(FakeClient([msg("refusal")]))
    assert record.status == "refusal"
    assert record.answer == ""


def test_refusal_ignores_partial_text() -> None:
    record = solve(FakeClient([msg("refusal", text("FINAL ANSWER: 4"))]))
    assert record.status == "refusal"
    assert record.answer == ""


def test_max_model_calls() -> None:
    client = FakeClient(
        [
            msg("tool_use", tool_use("tu1", "chess_best_move", {"fen": "bad"})),
            msg("tool_use", tool_use("tu2", "chess_best_move", {"fen": "bad"})),
            msg("end_turn", text("FINAL ANSWER: never reached")),
        ]
    )
    record = solve(client, max_model_calls=2)
    assert record.status == "no_answer"
    assert "max_model_calls" in (record.error or "")
    assert record.answer == ""
    assert len(client.calls) == 2


def test_deadline_passed_returns_timeout_without_calling() -> None:
    client = FakeClient([msg("end_turn", text("FINAL ANSWER: 1"))])
    record = solve(client, deadline_s=-1.0)
    assert record.status == "timeout"
    assert record.answer == ""
    assert client.calls == []


# --- tool calls made by a running script ---------------------------------------

PAGE = {"url": "https://example.com/page"}


def record_tool_runs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any], bool]]:
    """Replace the tool runner: keep what it was asked and answer with a short text."""
    runs: list[tuple[str, dict[str, Any], bool]] = []

    def run(
        name: str, raw_input: dict[str, Any], *, from_code: bool = False
    ) -> tuple[list[dict[str, Any]], bool]:
        runs.append((name, raw_input, from_code))
        return [{"type": "text", "text": f"result {len(runs)}"}], False

    monkeypatch.setattr("quarry.agent.execute_client_tool", run)
    return runs


def script_pause(n: int, **kwargs: Any) -> SimpleNamespace:  # noqa: ANN401
    """A response that stops because the running script called open_url."""
    return msg(
        "tool_use",
        server_tool_use("code_execution", {"code": "await open_url(...)"}, id=f"srv{n}"),
        tool_use(f"tu{n}", "open_url", PAGE, caller=code_caller(f"srv{n}")),
        **kwargs,
    )


def direct_call(n: int) -> SimpleNamespace:
    return msg("tool_use", tool_use(f"d{n}", "open_url", PAGE, caller=direct_caller()))


ANSWER = msg("end_turn", text("FINAL ANSWER: 7"))


@pytest.mark.parametrize(
    ("caller", "from_code"),
    [
        (code_caller(), True),
        (code_caller(type="code_execution_20250825"), True),
        (direct_caller(), False),
        (None, False),
    ],
)
def test_tool_is_told_whether_a_script_or_the_model_called_it(
    monkeypatch: pytest.MonkeyPatch, caller: SimpleNamespace | None, from_code: bool
) -> None:
    runs = record_tool_runs(monkeypatch)
    client = FakeClient([msg("tool_use", tool_use("tu1", "open_url", PAGE, caller=caller)), ANSWER])
    record = solve(client)
    assert runs == [("open_url", PAGE, from_code)]
    assert record.answer == "7"
    (call,) = record.tool_calls
    assert (call.kind, call.name, call.ok) == ("client", "open_url", True)


def test_tool_use_block_without_a_caller_attribute_is_a_direct_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = record_tool_runs(monkeypatch)
    bare = SimpleNamespace(type="tool_use", id="tu1", name="open_url", input=PAGE)
    solve(FakeClient([msg("tool_use", bare), ANSWER]))
    assert runs == [("open_url", PAGE, False)]


@pytest.mark.parametrize(
    ("caller", "from_code"),
    [
        (BetaServerToolCaller20260120(type="code_execution_20260120", tool_id="srvtoolu_1"), True),
        (BetaServerToolCaller(type="code_execution_20250825", tool_id="srvtoolu_1"), True),
        (BetaDirectCaller(type="direct"), False),
        (None, False),
    ],
)
def test_caller_is_read_from_the_sdk_block_types(
    monkeypatch: pytest.MonkeyPatch,
    caller: Any,  # noqa: ANN401
    from_code: bool,
) -> None:
    runs = record_tool_runs(monkeypatch)
    block = BetaToolUseBlock(
        id="toolu_1", name="open_url", input=PAGE, type="tool_use", caller=caller
    )
    client = FakeClient([msg("tool_use", block), ANSWER])
    solve(client)
    assert runs == [("open_url", PAGE, from_code)]
    # The block goes back as the same object, so the caller goes back with it.
    echoed = client.calls[1]["messages"][1]["content"][0]
    assert echoed is block
    assert echoed.caller == caller


def test_script_call_goes_back_unchanged_and_is_answered_with_results_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record_tool_runs(monkeypatch)
    first = script_pause(1, container_id="c1")
    client = FakeClient([first, ANSWER])
    solve(client)

    second = client.calls[1]
    assert second["container"] == "c1"
    assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
    assert second["messages"][1] == {"role": "assistant", "content": first.content}
    assert second["messages"][1]["content"] is first.content
    assert first.content[1].caller == code_caller("srv1")
    assert second["messages"][2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "tu1",
            "content": [{"type": "text", "text": "result 1"}],
            "is_error": False,
        }
    ]


def test_several_script_calls_in_one_response_are_all_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = record_tool_runs(monkeypatch)
    first = msg(
        "tool_use",
        server_tool_use("code_execution", {"code": "gather"}, id="srv1"),
        tool_use("tu1", "open_url", PAGE, caller=code_caller("srv1")),
        tool_use(
            "tu2", "open_url", {"url": "https://example.com/other"}, caller=code_caller("srv1")
        ),
    )
    client = FakeClient([first, ANSWER])
    solve(client, max_model_calls=1)
    assert [run[2] for run in runs] == [True, True]
    assert [r["tool_use_id"] for r in tool_results(client.calls[1]["messages"][-1])] == [
        "tu1",
        "tu2",
    ]


def test_script_pauses_do_not_use_up_the_model_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    runs = record_tool_runs(monkeypatch)
    client = FakeClient([script_pause(1), script_pause(2), script_pause(3), ANSWER])
    record = solve(client, max_model_calls=1)
    assert record.status == "ok"
    assert record.answer == "7"
    assert len(client.calls) == 4
    assert len(runs) == 3


def test_model_call_after_a_script_pause_counts_again(monkeypatch: pytest.MonkeyPatch) -> None:
    record_tool_runs(monkeypatch)
    client = FakeClient([script_pause(1), direct_call(1), direct_call(2), ANSWER])
    record = solve(client, max_model_calls=2)
    # Request 1 and request 3 are model calls; request 2 only continued the script.
    assert record.status == "no_answer"
    assert record.error == "max_model_calls"
    assert len(client.calls) == 3


def test_script_pauses_have_a_cap_of_their_own(monkeypatch: pytest.MonkeyPatch) -> None:
    runs = record_tool_runs(monkeypatch)
    client = FakeClient([script_pause(1), script_pause(2), script_pause(3), ANSWER])
    record = solve(client, max_tool_pauses=2)
    assert record.status == "no_answer"
    assert record.error == "max_tool_pauses"
    assert record.answer == ""
    assert len(client.calls) == 3
    assert len(runs) == 3


def test_last_allowed_pause_can_still_bring_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    record_tool_runs(monkeypatch)
    client = FakeClient([script_pause(1), script_pause(2), ANSWER])
    record = solve(client, max_model_calls=1, max_tool_pauses=2)
    assert record.status == "ok"
    assert len(client.calls) == 3


def test_pause_cap_comes_from_the_config() -> None:
    assert (MAX_MODEL_CALLS, MAX_TOOL_PAUSES) == (30, 100)
    agent = QuarryAgent(FakeClient([]))
    assert (agent.max_model_calls, agent.max_tool_pauses) == (30, 100)


def test_script_call_next_to_a_direct_call_counts_as_a_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = record_tool_runs(monkeypatch)
    mixed = msg(
        "tool_use",
        tool_use("tu1", "open_url", PAGE, caller=code_caller()),
        tool_use("tu2", "open_url", PAGE, caller=direct_caller()),
    )
    client = FakeClient([mixed, ANSWER])
    record = solve(client, max_model_calls=1)
    assert [run[2] for run in runs] == [True, False]
    assert record.status == "no_answer"
    assert record.error == "max_model_calls"
    assert len(client.calls) == 1


def test_direct_call_counts_as_a_model_call(monkeypatch: pytest.MonkeyPatch) -> None:
    record_tool_runs(monkeypatch)
    client = FakeClient([direct_call(1), ANSWER])
    record = solve(client, max_model_calls=1)
    assert record.error == "max_model_calls"
    assert len(client.calls) == 1


def test_server_pause_turn_still_counts_as_a_model_call() -> None:
    client = FakeClient([msg("pause_turn", server_tool_use("web_search", {"query": "x"})), ANSWER])
    record = solve(client, max_model_calls=1)
    assert record.error == "max_model_calls"
    assert len(client.calls) == 1


def test_request_after_the_script_has_finished_is_a_model_call_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record_tool_runs(monkeypatch)
    server_pause = msg("pause_turn", server_tool_use("web_search", {"query": "x"}))
    client = FakeClient([script_pause(1), server_pause, ANSWER])
    record = solve(client, max_model_calls=1)
    assert record.error == "max_model_calls"
    assert len(client.calls) == 2

    client = FakeClient([script_pause(1), msg("end_turn", text("I think 7")), ANSWER])
    record = solve(client, max_model_calls=1)
    assert record.error == "max_model_calls"
    assert len(client.calls) == 2


def test_script_call_of_a_declined_attempt_is_not_a_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    runs = record_tool_runs(monkeypatch)
    client = FakeClient(
        [
            msg(
                "tool_use",
                tool_use("old", "open_url", PAGE, caller=code_caller()),
                fallback(),
                tool_use("new", "open_url", PAGE, caller=direct_caller()),
            ),
            ANSWER,
        ]
    )
    record = solve(client, max_model_calls=1)
    assert runs == [("open_url", PAGE, False)]
    assert record.error == "max_model_calls"


def test_json_retry_of_a_request_that_answers_a_pause_counts_as_a_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record_tool_runs(monkeypatch)
    client = FakeClient([script_pause(1), ValueError("bad json"), ANSWER])
    record = solve(client, max_model_calls=1, max_tool_pauses=2)
    assert record.status == "ok"
    assert len(client.calls) == 3
    assert client.calls[2]["messages"] == client.calls[1]["messages"]

    client = FakeClient([script_pause(1), ValueError("bad json"), ANSWER])
    record = solve(client, max_model_calls=1, max_tool_pauses=1)
    assert record.status == "no_answer"
    assert record.error == "max_tool_pauses"
    assert len(client.calls) == 2


def test_json_retry_of_a_model_call_counts_as_a_model_call() -> None:
    client = FakeClient([ValueError("bad json"), ANSWER])
    record = solve(client, max_model_calls=1)
    assert record.status == "no_answer"
    assert record.error == "max_model_calls"
    assert len(client.calls) == 1

    client = FakeClient([ValueError("bad json"), ANSWER])
    assert solve(client, max_model_calls=2).status == "ok"


def test_json_retries_are_still_limited_while_a_script_is_paused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record_tool_runs(monkeypatch)
    client = FakeClient([script_pause(1)] + [ValueError("bad json")] * 4)
    record = solve(client)
    assert record.status == "error"
    assert record.error == "ValueError"
    assert len(client.calls) == 4


def test_deadline_ends_a_run_of_script_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    record_tool_runs(monkeypatch)
    ticks = iter(range(0, 10_000, 10))
    monkeypatch.setattr("quarry.agent.time.monotonic", lambda: float(next(ticks)))
    client = FakeClient([script_pause(n) for n in range(50)])
    record = solve(client, deadline_s=200.0)
    assert record.status == "timeout"
    assert 1 <= len(client.calls) < 50


# --- server tool calls that failed ---------------------------------------------


def test_server_tool_call_with_an_error_result_is_recorded_as_failed() -> None:
    client = FakeClient(
        [
            msg(
                "end_turn",
                server_tool_use("web_fetch", {"url": "https://example.com/a"}, id="s1"),
                server_tool_result("s1", "web_fetch_tool_result", error="url_not_accessible"),
                text("FINAL ANSWER: 7"),
            )
        ]
    )
    record = solve(client)
    (call,) = record.tool_calls
    assert (call.kind, call.name, call.ok) == ("server", "web_fetch", False)
    assert record.answer == "7"


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("web_search", "web_search_tool_result"),
        ("web_fetch", "web_fetch_tool_result"),
        ("code_execution", "code_execution_tool_result"),
        ("bash_code_execution", "bash_code_execution_tool_result"),
        ("text_editor_code_execution", "text_editor_code_execution_tool_result"),
    ],
)
def test_every_kind_of_server_tool_error_is_recognised(name: str, kind: str) -> None:
    client = FakeClient(
        [
            msg(
                "end_turn",
                server_tool_use(name, {}, id="s1"),
                server_tool_result("s1", kind, error="unavailable"),
                text("FINAL ANSWER: 7"),
            )
        ]
    )
    (call,) = solve(client).tool_calls
    assert call.ok is False


def test_only_the_failed_server_tool_call_is_marked() -> None:
    events: list[AgentEvent] = []
    fetched = SimpleNamespace(type="web_fetch_result", url="https://example.com/b")
    client = FakeClient(
        [
            msg(
                "end_turn",
                server_tool_use("web_search", {"query": "x"}, id="s1"),
                server_tool_result("s1"),
                server_tool_use("web_fetch", {"url": "https://example.com/a"}, id="s2"),
                server_tool_result("s2", "web_fetch_tool_result", error="url_not_in_prior_context"),
                server_tool_use("web_fetch", {"url": "https://example.com/b"}, id="s3"),
                SimpleNamespace(type="web_fetch_tool_result", tool_use_id="s3", content=fetched),
                text("FINAL ANSWER: 7"),
            )
        ]
    )
    record = QuarryAgent(client).solve(TASK, NO_FILE, on_event=events.append)
    assert [(c.name, c.ok) for c in record.tool_calls] == [
        ("web_search", True),
        ("web_fetch", False),
        ("web_fetch", True),
    ]
    assert [e.kind for e in events] == ["start", "tool", "tool", "tool", "answer"]


def test_server_tool_result_in_a_later_response_leaves_the_call_as_it_was() -> None:
    client = FakeClient(
        [
            msg(
                "pause_turn",
                server_tool_use("web_fetch", {"url": "https://example.com/a"}, id="s1"),
            ),
            msg(
                "end_turn",
                server_tool_result("s1", "web_fetch_tool_result", error="url_not_accessible"),
                text("FINAL ANSWER: 7"),
            ),
        ]
    )
    (call,) = solve(client).tool_calls
    assert (call.name, call.ok) == ("web_fetch", True)


# --- errors ------------------------------------------------------------------


def test_api_error_becomes_error_status() -> None:
    client = FakeClient([anthropic.APIConnectionError(request=REQUEST)])
    record = solve(client)
    assert record.status == "error"
    assert record.error == "APIConnectionError"
    assert record.answer == ""


def test_api_status_error_reports_class_and_status_only() -> None:
    response = httpx2.Response(429, request=REQUEST)
    error = anthropic.RateLimitError(
        "secret detail from the body", response=response, body={"k": "v"}
    )
    record = solve(FakeClient([error]))
    assert record.status == "error"
    assert record.error == "RateLimitError (status 429)"


def test_unexpected_exception_reports_class_name_only() -> None:
    record = solve(FakeClient([RuntimeError("raw text that must not leak")]))
    assert record.status == "error"
    assert record.error == "RuntimeError"


def test_error_keeps_usage_and_tool_calls_from_earlier_calls() -> None:
    usage = SimpleNamespace(input_tokens=1_000_000, output_tokens=0)
    client = FakeClient(
        [
            msg("pause_turn", server_tool_use("web_search", {"query": "x"}), usage=usage),
            anthropic.APIConnectionError(request=REQUEST),
        ]
    )
    record = solve(client)
    assert record.status == "error"
    assert record.usage.input_tokens == 1_000_000
    assert record.cost_usd == pytest.approx(4.00)
    assert len(record.tool_calls) == 1


def test_unparseable_tool_input_is_asked_again() -> None:
    client = FakeClient([ValueError("bad json"), msg("end_turn", text("FINAL ANSWER: 3"))])
    record = solve(client)
    assert record.status == "ok"
    assert record.answer == "3"
    assert len(client.calls) == 2
    assert client.calls[1]["messages"] == client.calls[0]["messages"]


def test_unparseable_tool_input_gives_up_after_two_retries() -> None:
    client = FakeClient([ValueError("bad json")] * 4)
    record = solve(client)
    assert record.status == "error"
    assert record.error == "ValueError"
    assert len(client.calls) == 3


# --- usage, timing, events ---------------------------------------------------


def test_usage_and_cost_add_up_over_calls() -> None:
    first = SimpleNamespace(
        input_tokens=1_000_000,
        output_tokens=50_000,
        server_tool_use=SimpleNamespace(web_search_requests=10),
    )
    second = SimpleNamespace(input_tokens=0, output_tokens=50_000, server_tool_use=None)
    client = FakeClient(
        [
            msg("pause_turn", server_tool_use("web_search", {"query": "x"}), usage=first),
            msg("end_turn", text("FINAL ANSWER: 7"), usage=second),
        ]
    )
    record = solve(client)
    assert record.usage == Usage(
        input_tokens=1_000_000, output_tokens=100_000, web_search_requests=10
    )
    assert record.cost_usd == pytest.approx(6.10)


def test_missing_usage_counts_as_zero() -> None:
    record = solve(FakeClient([msg("end_turn", text("FINAL ANSWER: 7"))]))
    assert record.usage == Usage()
    assert record.cost_usd == 0.0


def test_record_carries_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter(range(100, 200))
    monkeypatch.setattr("quarry.agent.time.monotonic", lambda: float(next(ticks)))
    monkeypatch.setattr("quarry.agent.time.time", lambda: 1_700_000_000.0)
    client = FakeClient(
        [
            msg("pause_turn", server_tool_use("web_search", {"query": "x"})),
            msg("tool_use", tool_use("tu1", "chess_best_move", {"fen": "bad"})),
            msg("end_turn", text("FINAL ANSWER: 7")),
        ]
    )
    record = solve(client)

    assert record.started_at == 1_700_000_000.0
    server, client_call = record.tool_calls
    assert 0 < server.at_s < client_call.at_s < record.duration_s


def test_tool_summary_is_short_and_single_line() -> None:
    query = "line one\nline two " + "x" * 200
    client = FakeClient(
        [
            msg("pause_turn", server_tool_use("web_search", {"query": query})),
            msg("end_turn", text("FINAL ANSWER: 7")),
        ]
    )
    (call,) = solve(client).tool_calls
    assert call.summary.startswith("web_search {'query': 'line one")
    assert "\n" not in call.summary
    assert len(call.summary) <= len("web_search ") + 80


def test_events_follow_the_run() -> None:
    events: list[AgentEvent] = []
    client = FakeClient(
        [
            msg("pause_turn", server_tool_use("web_search", {"query": "x"})),
            msg("tool_use", tool_use("tu1", "chess_best_move", {"fen": "bad"})),
            msg("end_turn", text("FINAL ANSWER: e4")),
        ]
    )
    record = QuarryAgent(client).solve(TASK, NO_FILE, on_event=events.append)

    assert [e.kind for e in events] == ["start", "tool", "tool", "answer"]
    assert {e.task_id for e in events} == {"t1"}
    assert [e.detail for e in events[1:3]] == [c.summary for c in record.tool_calls]
    assert events[-1].detail == "e4"


@pytest.mark.parametrize(
    ("scripted", "kwargs", "detail"),
    [
        ([msg("refusal")], {}, "refusal"),
        ([msg("max_tokens", text("cut"))], {}, "no_answer"),
        ([msg("end_turn", text("FINAL ANSWER: 1"))], {"deadline_s": -1.0}, "timeout"),
        ([msg("end_turn", text("FINAL ANSWER: 1"))], {"max_model_calls": 0}, "max_model_calls"),
        ([anthropic.APIConnectionError(request=REQUEST)], {}, "APIConnectionError"),
    ],
)
def test_failed_runs_end_with_an_error_event(
    scripted: list[Any], kwargs: dict[str, Any], detail: str
) -> None:
    events: list[AgentEvent] = []
    QuarryAgent(FakeClient(scripted), **kwargs).solve(TASK, NO_FILE, on_event=events.append)
    assert [e.kind for e in events] == ["start", "error"]
    assert detail in events[-1].detail


def test_event_sink_exception_does_not_break_the_solve() -> None:
    def broken_sink(_: AgentEvent) -> None:
        raise RuntimeError("ui is gone")

    client = FakeClient([msg("end_turn", text("FINAL ANSWER: Paris"))])
    record = QuarryAgent(client).solve(TASK, NO_FILE, on_event=broken_sink)
    assert record.status == "ok"
    assert record.answer == "Paris"

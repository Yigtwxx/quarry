from types import SimpleNamespace

import pytest

from quarry.cost import cost_usd, usage_from_response
from quarry.models import Usage


def test_cost_usd_tokens_and_searches() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=100_000, web_search_requests=10)
    assert cost_usd(usage) == pytest.approx(6.10)


def test_cost_usd_cache_prices() -> None:
    usage = Usage(cache_read_input_tokens=1_000_000, cache_creation_input_tokens=1_000_000)
    assert cost_usd(usage) == pytest.approx(0.20 + 5.00)


def test_cost_usd_empty_usage_is_free() -> None:
    assert cost_usd(Usage()) == 0.0


def test_usage_from_response_reads_every_field() -> None:
    raw = SimpleNamespace(
        input_tokens=10,
        output_tokens=20,
        cache_read_input_tokens=30,
        cache_creation_input_tokens=40,
        server_tool_use=SimpleNamespace(web_search_requests=3, web_fetch_requests=5),
    )
    assert usage_from_response(raw) == Usage(
        input_tokens=10,
        output_tokens=20,
        cache_read_input_tokens=30,
        cache_creation_input_tokens=40,
        web_search_requests=3,
    )


def test_usage_from_response_none_is_zero() -> None:
    assert usage_from_response(None) == Usage()


def test_usage_from_response_missing_and_none_fields_are_zero() -> None:
    raw = SimpleNamespace(input_tokens=7, output_tokens=None, server_tool_use=None)
    assert usage_from_response(raw) == Usage(input_tokens=7)


def test_usage_from_response_none_search_count_is_zero() -> None:
    raw = SimpleNamespace(server_tool_use=SimpleNamespace(web_search_requests=None))
    assert usage_from_response(raw) == Usage()

"""Token usage from API responses and what it costs in USD."""

from typing import Any

from quarry.config import PRICE_PER_MTOK, WEB_SEARCH_USD
from quarry.models import Usage


def _count(source: Any, name: str) -> int:  # noqa: ANN401
    # A missing field and an explicit None both count as 0.
    return getattr(source, name, None) or 0


def usage_from_response(usage: Any) -> Usage:  # noqa: ANN401
    """Read a response's usage object into our own Usage."""
    return Usage(
        input_tokens=_count(usage, "input_tokens"),
        output_tokens=_count(usage, "output_tokens"),
        cache_read_input_tokens=_count(usage, "cache_read_input_tokens"),
        cache_creation_input_tokens=_count(usage, "cache_creation_input_tokens"),
        web_search_requests=_count(getattr(usage, "server_tool_use", None), "web_search_requests"),
    )


def cost_usd(usage: Usage) -> float:
    """List-price cost: tokens per million plus a flat fee per web search."""
    tokens = (
        usage.input_tokens * PRICE_PER_MTOK["input"]
        + usage.output_tokens * PRICE_PER_MTOK["output"]
        + usage.cache_read_input_tokens * PRICE_PER_MTOK["cache_read"]
        + usage.cache_creation_input_tokens * PRICE_PER_MTOK["cache_write"]
    )
    return tokens / 1_000_000 + usage.web_search_requests * WEB_SEARCH_USD

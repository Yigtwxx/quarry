"""quarry's client tools as smolagents tools, and the framework's own web tools."""

import base64
import io
import json
import re
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from markdownify import markdownify
from PIL import Image
from smolagents import Tool, VisitWebpageTool, WebSearchTool

from quarry.tools import CLIENT_TOOLS, ClientTool, execute_client_tool
from quarry.tools.errors import ToolError
from quarry.tools.web import CODE_MAX_CHARS, WEB_FETCH_HINT, fetch_url, is_blocked

OPEN_URL_DESCRIPTION = (
    "GET a URL you built yourself (an API query, a data file, an archived copy, an old page "
    "version). Returns a dict with status, url (after redirects), content_type, truncated and "
    "text. Text formats only; HTTP error statuses come back as results."
)
FETCH_ERROR = "Error fetching the webpage: "
SEARCH_INTERVAL_S = 1.0  # between two searches, over all tasks

_search_lock = threading.Lock()
_last_search = 0.0


def _schema_inputs(tool: ClientTool) -> dict[str, dict[str, Any]]:
    """The tool's input model in the form smolagents wants."""
    schema = tool.input_model.model_json_schema()
    inputs: dict[str, dict[str, Any]] = {}
    for name, field in schema["properties"].items():
        kinds = [k["type"] for k in field.get("anyOf", [field]) if k["type"] != "null"]
        inputs[name] = {"type": kinds[0], "description": field["description"]}
        if name not in schema.get("required", []):
            inputs[name]["description"] += f" Optional, default {field.get('default')}."
            inputs[name]["nullable"] = True
    return inputs


class SharedTool(Tool):
    """One of quarry's client tools. Runs through the same code, limits and checks."""

    skip_forward_signature_validation = True  # one forward for tools with different inputs

    def __init__(self, tool: ClientTool) -> None:
        self.name = tool.name
        self.description = OPEN_URL_DESCRIPTION if tool.name == "open_url" else tool.description
        self.inputs = _schema_inputs(tool)
        self.output_type = "object" if tool.name == "open_url" else "string"
        # A tool can only hand text to the script. Images wait here for the step callback.
        self.images: list[Image.Image] = []
        super().__init__()

    def forward(self, *args: object, **kwargs: object) -> str | dict[str, Any]:
        raw = dict(zip(self.inputs, args, strict=False)) | kwargs
        blocks, is_error = execute_client_tool(self.name, raw, from_code=True)
        text = "\n".join(block["text"] for block in blocks if block["type"] == "text")
        if is_error:
            raise ToolError(text.replace(WEB_FETCH_HINT, ""))
        for block in blocks:
            if block["type"] == "image":
                data = base64.b64decode(block["source"]["data"])
                self.images.append(Image.open(io.BytesIO(data)))
        if self.images:
            text += "\nThe frames are shown after the output of this step."
        return json.loads(text) if self.output_type == "object" else text


class VisitWebpage(VisitWebpageTool):
    """The framework's page tool over quarry's fetcher, which opens public addresses only
    and refuses the blocked domains on every redirect."""

    def forward(self, url: str) -> str:
        try:
            page = fetch_url(url, CODE_MAX_CHARS)
        except ToolError as exc:
            return FETCH_ERROR + str(exc).replace(WEB_FETCH_HINT, "")
        if page["status"] >= 400:
            return f"{FETCH_ERROR}HTTP status {page['status']}"
        text = re.sub(r"\n{3,}", "\n\n", markdownify(page["text"]).strip())
        return self._truncate_content(text, self.max_output_length)


class WebSearch(WebSearchTool):
    """The framework's search, without results from the blocked domains."""

    def search(self, query: str) -> list[dict[str, str]]:
        global _last_search
        with _search_lock:
            time.sleep(max(0.0, _last_search + SEARCH_INTERVAL_S - time.monotonic()))
            _last_search = time.monotonic()
        results = super().search(query)
        return [r for r in results if not is_blocked((urlsplit(r["link"]).hostname or "").lower())]


def make_tools() -> list[Tool]:
    """A set of tools for one task."""
    return [WebSearch(), VisitWebpage(), *(SharedTool(tool) for tool in CLIENT_TOOLS.values())]

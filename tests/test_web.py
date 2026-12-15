"""open_url: a fake session and a fake resolver stand in for the network."""

import json
import socket
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest
import requests
import requests.adapters
from requests.structures import CaseInsensitiveDict

from quarry.config import BLOCKED_DOMAINS
from quarry.tools import CLIENT_TOOLS, execute_client_tool, web
from quarry.tools.errors import ToolError

PUBLIC_V4 = "93.184.216.34"
OTHER_V4 = "93.184.216.35"
PUBLIC_V6 = "2606:2800:220:1:248:1893:25c8:1946"
HTML = "text/html; charset=utf-8"


class Page:
    """One scripted answer of the fake session."""

    def __init__(
        self,
        body: bytes | str = b"",
        *,
        status: int = 200,
        content_type: str | None = HTML,
        location: str | None = None,
    ) -> None:
        self.body = body.encode("utf-8") if isinstance(body, str) else body
        self.status = status
        self.content_type = content_type
        self.location = location


class FakeResponse:
    def __init__(self, page: Page, on_chunk: Any = None) -> None:  # noqa: ANN401
        self.status_code = page.status
        self.headers: CaseInsensitiveDict[str] = CaseInsensitiveDict()
        if page.content_type is not None:
            self.headers["Content-Type"] = page.content_type
        if page.location is not None:
            self.headers["Location"] = page.location
        self._body = page.body
        self._on_chunk = on_chunk
        self.bytes_served = 0
        self.closed = False

    def iter_content(self, chunk_size: int = 1) -> Iterator[bytes]:
        for start in range(0, len(self._body), chunk_size):
            chunk = self._body[start : start + chunk_size]
            self.bytes_served += len(chunk)
            if self._on_chunk is not None:
                self._on_chunk()
            yield chunk

    def close(self) -> None:
        self.closed = True


class FakeNet:
    """The pages of a made-up web and the addresses its names resolve to."""

    def __init__(self, pages: dict[str, Any], dns: dict[str, list[str]] | None = None) -> None:
        self.pages = pages
        self.dns = {"example.com": [PUBLIC_V4]} if dns is None else dns
        self.lookups: list[str] = []
        self.requests: list[tuple[str, str | None]] = []  # (url, address the host was pinned to)
        self.kwargs: list[dict[str, Any]] = []
        self.responses: list[FakeResponse] = []
        self.sessions_closed = 0
        self.on_chunk: Any = None
        self._pins: dict[str, str] = {}

    def resolve(self, host: str) -> list[str]:
        self.lookups.append(host)
        if host not in self.dns:
            raise socket.gaierror(8, f"nodename nor servname provided: {host}")
        return self.dns[host]

    def open_session(self, pins: dict[str, str]) -> "FakeNet":
        self._pins = pins
        return self

    def get(self, url: str, **kwargs: Any) -> FakeResponse:  # noqa: ANN401
        host = urlsplit(url).hostname or ""
        self.requests.append((url, self._pins.get(host)))
        self.kwargs.append(kwargs)
        item = self.pages[url]
        if isinstance(item, list):
            item = item.pop(0)
        if isinstance(item, Exception):
            raise item
        response = FakeResponse(item, self.on_chunk)
        self.responses.append(response)
        return response

    def close(self) -> None:
        self.sessions_closed += 1


def fake_net(
    monkeypatch: pytest.MonkeyPatch,
    pages: dict[str, Any] | None = None,
    dns: dict[str, list[str]] | None = None,
) -> FakeNet:
    net = FakeNet(pages or {}, dns)
    monkeypatch.setattr(web, "open_session", net.open_session)
    monkeypatch.setattr(web, "resolve_host", net.resolve)
    return net


def refusal(url: str) -> str:
    with pytest.raises(ToolError) as caught:
        web.fetch_url(url, web.DIRECT_MAX_CHARS)
    return str(caught.value)


# --- the result ---------------------------------------------------------------


def test_fetch_returns_status_final_url_type_and_text(monkeypatch: pytest.MonkeyPatch) -> None:
    net = fake_net(monkeypatch, {"https://example.com/data?year=1999": Page("<p>hello</p>")})
    result = web.fetch_url("https://example.com/data?year=1999", web.DIRECT_MAX_CHARS)
    assert result == {
        "status": 200,
        "url": "https://example.com/data?year=1999",
        "content_type": "text/html",
        "truncated": False,
        "text": "<p>hello</p>",
    }
    assert net.requests == [("https://example.com/data?year=1999", PUBLIC_V4)]
    assert net.sessions_closed == 1
    assert net.responses[0].closed is True


def test_request_is_streamed_without_automatic_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    net = fake_net(monkeypatch, {"https://example.com/": Page("x")})
    web.fetch_url("https://example.com/", web.DIRECT_MAX_CHARS)
    (kwargs,) = net.kwargs
    assert kwargs["stream"] is True
    assert kwargs["allow_redirects"] is False
    assert kwargs["timeout"] == (web.CONNECT_TIMEOUT_S, web.READ_TIMEOUT_S)
    assert (web.CONNECT_TIMEOUT_S, web.READ_TIMEOUT_S, web.TOTAL_TIMEOUT_S) == (10.0, 30.0, 60.0)


@pytest.mark.parametrize("status", [403, 404, 429, 500, 503])
def test_http_error_status_is_a_normal_result(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    fake_net(monkeypatch, {"https://example.com/gone": Page("not here", status=status)})
    result = web.fetch_url("https://example.com/gone", web.DIRECT_MAX_CHARS)
    assert (result["status"], result["text"]) == (status, "not here")


def test_tool_returns_one_text_block_of_json(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_net(monkeypatch, {"https://example.com/": Page("näme ✓")})
    content, is_error = execute_client_tool("open_url", {"url": "https://example.com/"})
    assert is_error is False
    (block,) = content
    assert block["type"] == "text"
    assert json.loads(block["text"]) == {
        "status": 200,
        "url": "https://example.com/",
        "content_type": "text/html",
        "truncated": False,
        "text": "näme ✓",
    }


# --- what may be opened -------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/file.txt",
        "file:///etc/passwd",
        "gopher://example.com/",
        "javascript:alert(1)",
        "data:text/plain,hello",
        "example.com/page",
        "//example.com/page",
        "http:///page",
        "",
    ],
)
def test_only_http_and_https_urls_are_opened(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    net = fake_net(monkeypatch)
    assert "http" in refusal(url)
    assert (net.lookups, net.requests) == ([], [])


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:8080/",
        "https://example.com:8443/",
        "http://example.com:22/",
        "http://example.com:0/",
        "http://example.com:99999/",
        "http://example.com:80:80/",
    ],
)
def test_other_ports_are_refused(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    net = fake_net(monkeypatch)
    assert "port" in refusal(url)
    assert (net.lookups, net.requests) == ([], [])


@pytest.mark.parametrize(
    ("url", "sent"),
    [
        ("http://example.com:80/a", "http://example.com/a"),
        ("https://example.com:443/a", "https://example.com/a"),
        ("http://example.com:443/a", "http://example.com:443/a"),
        ("https://example.com:/a", "https://example.com/a"),
    ],
)
def test_ports_80_and_443_are_allowed(monkeypatch: pytest.MonkeyPatch, url: str, sent: str) -> None:
    fake_net(monkeypatch, {sent: Page("ok")})
    assert web.fetch_url(url, web.DIRECT_MAX_CHARS)["url"] == sent


@pytest.mark.parametrize(
    "url",
    [
        "http://user:secret@example.com/",
        "http://user@example.com/",
        "http://@example.com/",
        "http://example.com\\@127.0.0.1/",
        "http://example.com@127.0.0.1/",
    ],
)
def test_user_and_password_in_the_url_are_refused(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    net = fake_net(monkeypatch)
    message = refusal(url)
    assert "secret" not in message
    assert (net.lookups, net.requests) == ([], [])


@pytest.mark.parametrize(
    "host",
    [
        "huggingface.co",
        "hf.co",
        "hf.space",
        "HuggingFace.CO",
        "huggingface.co.",
        "datasets.huggingface.co",
        "a.b.hf.space",
        "someone-agent.hf.space.",
        "ｈｆ.ｃｏ",  # full-width letters
        "huggingface。co",  # ideographic full stop
        "hugging​face.co",  # zero-width space
        "WWW.HF.CO:443",
    ],
)
def test_blocked_domains_and_their_subdomains_are_refused(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    net = fake_net(monkeypatch, dns={})
    assert "blocked" in refusal(f"https://{host}/datasets/some/page")
    assert (net.lookups, net.requests) == ([], [])


def test_every_blocked_domain_of_the_config_is_covered(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_net(monkeypatch, dns={})
    for domain in BLOCKED_DOMAINS:
        assert "blocked" in refusal(f"https://{domain}/")
        assert "blocked" in refusal(f"http://sub.{domain}/")


@pytest.mark.parametrize("host", ["nothuggingface.co", "hf.co.example.com", "myhf.space"])
def test_a_name_that_only_looks_like_a_blocked_domain_is_opened(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    fake_net(monkeypatch, {f"https://{host}/": Page("ok")}, dns={host: [PUBLIC_V4]})
    assert web.fetch_url(f"https://{host}/", web.DIRECT_MAX_CHARS)["text"] == "ok"


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "127.8.9.10",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",  # cloud metadata
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "255.255.255.255",
        "192.0.2.1",
        "[::1]",
        "[::]",
        "[fe80::1]",
        "[fec0::1]",
        "[fc00::1]",
        "[fd00:ec2::254]",  # cloud metadata over IPv6
        "[ff02::1]",
        "[::ffff:127.0.0.1]",
        "[::ffff:7f00:1]",
        "[::ffff:a9fe:a9fe]",
        "[::ffff:224.0.0.1]",
        "[::ffff:240.0.0.1]",
        "[::127.0.0.1]",
        "[64:ff9b::7f00:1]",  # NAT64 forms of 127.0.0.1 and 10.0.0.1
        "[64:ff9b::a00:1]",
        "[2002:7f00:1::]",
        "[2001:db8::1]",
        "[0:0:0:0:0:0:0:1]",
    ],
)
def test_address_literals_that_are_not_public_are_refused(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    net = fake_net(monkeypatch, dns={})
    assert "public" in refusal(f"http://{host}/latest/meta-data/")
    assert (net.lookups, net.requests) == ([], [])


@pytest.mark.parametrize(
    "host",
    [
        "127.1",
        "2130706433",
        "0x7f000001",
        "0177.0.0.1",
        "0x7f.0.0.1",
        "127.0.0.1.",
        "1.2.3",
        "[::1%25lo0]",
        "[fe80::1%eth0]",
        f"[{PUBLIC_V6}%25en0]",
        "[v1.fe80::a]",
        "[::1",
        "exa mple.com",
        "ex%61mple.com",
        "a..example.com",
        ".example.com",
        "-",
        "x" * 64 + ".example.com",
    ],
)
def test_odd_host_spellings_are_refused_before_any_lookup(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    # A resolver that calls everything public: the refusal must not depend on it.
    net = fake_net(monkeypatch)
    monkeypatch.setattr(web, "resolve_host", lambda _host: [PUBLIC_V4])
    refusal(f"http://{host}/")
    assert net.requests == []


@pytest.mark.parametrize(
    "addresses",
    [
        ["127.0.0.1"],
        ["10.1.2.3"],
        ["169.254.169.254"],
        ["::1"],
        ["fe80::1%en0"],
        [f"{PUBLIC_V6}%en0"],
        ["::ffff:10.0.0.1"],
        [PUBLIC_V4, "192.168.0.10"],  # one private address among public ones is enough
        [PUBLIC_V6, "fd12:3456::1"],
        ["192.168.0.10", PUBLIC_V4],
        ["not an address"],
        [],
    ],
)
def test_a_name_with_any_address_that_is_not_public_is_refused(
    monkeypatch: pytest.MonkeyPatch, addresses: list[str]
) -> None:
    net = fake_net(monkeypatch, dns={"inside.example.com": addresses})
    message = refusal("http://inside.example.com/admin")
    assert "public" in message
    assert net.lookups == ["inside.example.com"]
    assert net.requests == []


def test_localhost_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    net = fake_net(monkeypatch, dns={"localhost": ["127.0.0.1", "::1"]})
    assert "public" in refusal("http://localhost/")
    assert net.requests == []


def test_ipv4_address_inside_an_ipv6_one_is_judged_as_the_ipv4_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What a DNS64 resolver and a dual-stack socket hand out for a public IPv4 host.
    addresses = ["64:ff9b::5db8:d822", "::ffff:93.184.216.34"]
    net = fake_net(
        monkeypatch, {"https://example.com/": Page("ok")}, dns={"example.com": addresses}
    )
    assert web.fetch_url("https://example.com/", web.DIRECT_MAX_CHARS)["text"] == "ok"
    assert net.requests == [("https://example.com/", "64:ff9b::5db8:d822")]


@pytest.mark.parametrize(
    ("url", "sent", "pinned"),
    [
        (f"http://{PUBLIC_V4}/a", f"http://{PUBLIC_V4}/a", PUBLIC_V4),
        (f"https://[{PUBLIC_V6}]/a", f"https://[{PUBLIC_V6}]/a", PUBLIC_V6),
        (
            "http://[2606:2800:0220:0001:0248:1893:25C8:1946]/a",
            f"http://[{PUBLIC_V6}]/a",
            PUBLIC_V6,
        ),
    ],
)
def test_public_address_literals_are_opened_without_a_lookup(
    monkeypatch: pytest.MonkeyPatch, url: str, sent: str, pinned: str
) -> None:
    net = fake_net(monkeypatch, {sent: Page("ok")}, dns={})
    assert web.fetch_url(url, web.DIRECT_MAX_CHARS)["url"] == sent
    assert net.requests == [(sent, pinned)]
    assert net.lookups == []


@pytest.mark.parametrize(
    ("url", "host", "sent"),
    [
        ("HTTP://EXAMPLE.COM/A?b=C#top", "example.com", "http://example.com/A?b=C"),
        ("https://example.com./a", "example.com", "https://example.com/a"),
        ("https://Example.Com", "example.com", "https://example.com/"),
        ("  https://example.com/a  ", "example.com", "https://example.com/a"),
        ("https://bücher.example/a", "xn--bcher-kva.example", "https://xn--bcher-kva.example/a"),
        ("https://BÜCHER.example/a", "xn--bcher-kva.example", "https://xn--bcher-kva.example/a"),
        ("https://ｅｘａｍｐｌｅ.com/a", "example.com", "https://example.com/a"),
    ],
)
def test_host_is_normalised_before_it_is_checked_and_used(
    monkeypatch: pytest.MonkeyPatch, url: str, host: str, sent: str
) -> None:
    net = fake_net(monkeypatch, {sent: Page("ok")}, dns={host: [PUBLIC_V4]})
    assert web.fetch_url(url, web.DIRECT_MAX_CHARS)["url"] == sent
    assert net.lookups == [host]
    assert net.requests == [(sent, PUBLIC_V4)]


@pytest.mark.parametrize(
    "url", ["http://exa\tmple.com/", "http://example.com/a\nb", "http://a\x00/"]
)
def test_control_characters_in_the_url_are_refused(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    net = fake_net(monkeypatch)
    refusal(url)
    assert (net.lookups, net.requests) == ([], [])


def test_connection_goes_to_the_address_that_was_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    net = fake_net(
        monkeypatch,
        {"https://example.com/": Page("ok")},
        dns={"example.com": [PUBLIC_V6, PUBLIC_V4]},
    )
    web.fetch_url("https://example.com/", web.DIRECT_MAX_CHARS)
    assert net.requests == [("https://example.com/", PUBLIC_V6)]
    assert net.lookups == ["example.com"]


def test_next_checked_address_is_tried_when_one_does_not_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    net = fake_net(
        monkeypatch,
        {"https://example.com/": [requests.ConnectTimeout("no route"), Page("ok")]},
        dns={"example.com": [PUBLIC_V6, PUBLIC_V4]},
    )
    assert web.fetch_url("https://example.com/", web.DIRECT_MAX_CHARS)["text"] == "ok"
    assert net.requests == [
        ("https://example.com/", PUBLIC_V6),
        ("https://example.com/", PUBLIC_V4),
    ]
    assert net.lookups == ["example.com"]


# --- redirects ----------------------------------------------------------------


def test_redirects_are_followed_by_hand_and_the_final_url_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    net = fake_net(
        monkeypatch,
        {
            "http://example.com/old": Page(status=301, location="https://www.example.com/new"),
            "https://www.example.com/new": Page(status=302, location="/final?x=1"),
            "https://www.example.com/final?x=1": Page("done"),
        },
        dns={"example.com": [PUBLIC_V4], "www.example.com": [OTHER_V4]},
    )
    result = web.fetch_url("http://example.com/old", web.DIRECT_MAX_CHARS)
    assert (result["status"], result["url"], result["text"]) == (
        200,
        "https://www.example.com/final?x=1",
        "done",
    )
    assert net.requests == [
        ("http://example.com/old", PUBLIC_V4),
        ("https://www.example.com/new", OTHER_V4),
        ("https://www.example.com/final?x=1", OTHER_V4),
    ]
    assert net.lookups == ["example.com", "www.example.com", "www.example.com"]
    assert all(response.closed for response in net.responses)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_every_redirect_status_is_followed(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    fake_net(
        monkeypatch,
        {
            "https://example.com/a": Page(status=status, location="b"),
            "https://example.com/b": Page("b"),
        },
    )
    assert web.fetch_url("https://example.com/a", web.DIRECT_MAX_CHARS)["text"] == "b"


@pytest.mark.parametrize(
    ("location", "word"),
    [
        ("http://127.0.0.1/admin", "public"),
        ("http://169.254.169.254/latest/meta-data/", "public"),
        ("http://[::1]/", "public"),
        ("http://[::ffff:127.0.0.1]/", "public"),
        ("http://inside.example.com/", "public"),
        ("//inside.example.com/", "public"),
        ("https://huggingface.co/datasets/x", "blocked"),
        ("https://HF.CO./x", "blocked"),
        ("https://x.hf.space/api", "blocked"),
        ("ftp://example.com/file", "http"),
        ("file:///etc/passwd", "http"),
        ("https://example.com:8443/", "port"),
        ("https://user:secret@example.com/", "password"),
    ],
)
def test_every_redirect_hop_is_checked_like_the_first_url(
    monkeypatch: pytest.MonkeyPatch, location: str, word: str
) -> None:
    net = fake_net(
        monkeypatch,
        {"https://example.com/start": Page(status=302, location=location)},
        dns={"example.com": [PUBLIC_V4], "inside.example.com": ["10.0.0.5"]},
    )
    message = refusal("https://example.com/start")
    assert word in message
    assert "secret" not in message
    assert net.requests == [("https://example.com/start", PUBLIC_V4)]
    assert net.responses[0].closed is True
    assert net.sessions_closed == 1


def test_a_name_is_resolved_and_checked_again_on_every_hop(monkeypatch: pytest.MonkeyPatch) -> None:
    net = fake_net(
        monkeypatch,
        {"https://example.com/a": Page(status=302, location="/b")},
    )
    answers = iter([[PUBLIC_V4], ["127.0.0.1"]])
    monkeypatch.setattr(web, "resolve_host", lambda _host: next(answers))
    assert "public" in refusal("https://example.com/a")
    assert net.requests == [("https://example.com/a", PUBLIC_V4)]


def _chain(length: int) -> dict[str, Page]:
    pages = {
        f"https://example.com/{i}": Page(status=302, location=f"/{i + 1}") for i in range(length)
    }
    pages[f"https://example.com/{length}"] = Page("end")
    return pages


def test_five_redirects_are_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    net = fake_net(monkeypatch, _chain(5))
    result = web.fetch_url("https://example.com/0", web.DIRECT_MAX_CHARS)
    assert (result["url"], result["text"]) == ("https://example.com/5", "end")
    assert len(net.requests) == 6
    assert web.MAX_REDIRECTS == 5


def test_a_sixth_redirect_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    net = fake_net(monkeypatch, _chain(6))
    assert "redirect" in refusal("https://example.com/0")
    assert len(net.requests) == 6
    assert all(response.closed for response in net.responses)


def test_a_redirect_status_without_a_location_is_returned_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_net(monkeypatch, {"https://example.com/a": Page("moved", status=302)})
    result = web.fetch_url("https://example.com/a", web.DIRECT_MAX_CHARS)
    assert (result["status"], result["text"]) == (302, "moved")


def test_a_location_sent_as_utf8_bytes_is_read_as_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    # Header values arrive decoded as Latin-1, whatever the server meant.
    location = "/café".encode().decode("latin-1")
    net = fake_net(
        monkeypatch,
        {
            "https://example.com/a": Page(status=302, location=location),
            "https://example.com/café": Page("ok"),
        },
    )
    assert web.fetch_url("https://example.com/a", web.DIRECT_MAX_CHARS)["text"] == "ok"
    assert net.requests[-1][0] == "https://example.com/café"


# --- content types, charset, size ---------------------------------------------


@pytest.mark.parametrize(
    ("header", "reported"),
    [
        ("text/plain", "text/plain"),
        ("TEXT/HTML; Charset=UTF-8", "text/html"),
        ("text/csv", "text/csv"),
        ("application/json", "application/json"),
        ("application/json;charset=utf-8", "application/json"),
        ("application/xml", "application/xml"),
        ("application/javascript", "application/javascript"),
        ("application/csv", "application/csv"),
        ("application/x-ndjson", "application/x-ndjson"),
        ("application/ld+json", "application/ld+json"),
        ("application/atom+xml", "application/atom+xml"),
        ("application/sparql-results+json", "application/sparql-results+json"),
        ("image/svg+xml", "image/svg+xml"),
    ],
)
def test_text_types_are_read(monkeypatch: pytest.MonkeyPatch, header: str, reported: str) -> None:
    fake_net(monkeypatch, {"https://example.com/f": Page("body", content_type=header)})
    result = web.fetch_url("https://example.com/f", web.DIRECT_MAX_CHARS)
    assert (result["content_type"], result["text"]) == (reported, "body")


@pytest.mark.parametrize(
    ("header", "named"),
    [
        ("application/pdf", "application/pdf"),
        ("image/png", "image/png"),
        ("application/octet-stream", "application/octet-stream"),
        ("application/zip", "application/zip"),
        ("audio/mpeg", "audio/mpeg"),
        ("Application/PDF; name=x", "application/pdf"),
        ("application/vnd.ms-excel", "application/vnd.ms-excel"),
        (None, "none"),
        ("", "none"),
    ],
)
def test_other_content_types_are_an_error_that_points_to_web_fetch(
    monkeypatch: pytest.MonkeyPatch, header: str | None, named: str
) -> None:
    net = fake_net(monkeypatch, {"https://example.com/f": Page(b"%PDF-1.7", content_type=header)})
    message = refusal("https://example.com/f")
    assert named in message
    assert "web_fetch" in message
    assert net.responses[0].bytes_served == 0
    assert net.responses[0].closed is True


def test_error_status_with_a_binary_body_still_reports_the_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    net = fake_net(
        monkeypatch,
        {
            "https://example.com/f.pdf": Page(
                b"\x00\x01", status=404, content_type="application/pdf"
            )
        },
    )
    result = web.fetch_url("https://example.com/f.pdf", web.DIRECT_MAX_CHARS)
    assert result == {
        "status": 404,
        "url": "https://example.com/f.pdf",
        "content_type": "application/pdf",
        "truncated": False,
        "text": "",
    }
    assert net.responses[0].bytes_served == 0


@pytest.mark.parametrize(
    ("header", "body", "text"),
    [
        ("text/plain; charset=iso-8859-1", "café".encode("latin-1"), "café"),
        ('text/plain; charset="windows-1252"', "“hi”".encode("cp1252"), "“hi”"),
        ("text/plain; charset=UTF-8", "café".encode(), "café"),
        ("text/plain", "café".encode(), "café"),
        ("text/plain", b"caf\xe9", "caf�"),
        ("text/plain; charset=no-such-charset", "café".encode(), "café"),
        ("text/plain; charset=zip", "café".encode(), "café"),  # a codec, but not a text one
        ("text/plain; charset=base64", b"Y2Fmw6k=", "Y2Fmw6k="),
        ("text/plain; charset=", "café".encode(), "café"),
    ],
)
def test_body_is_decoded_with_the_declared_charset_or_utf8(
    monkeypatch: pytest.MonkeyPatch, header: str, body: bytes, text: str
) -> None:
    fake_net(monkeypatch, {"https://example.com/t": Page(body, content_type=header)})
    assert web.fetch_url("https://example.com/t", web.DIRECT_MAX_CHARS)["text"] == text


def test_text_that_cannot_be_sent_as_utf8_is_made_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    page = Page(rb"a\ud800b", content_type="text/plain; charset=unicode_escape")
    fake_net(monkeypatch, {"https://example.com/t": page})
    text = web.fetch_url("https://example.com/t", web.DIRECT_MAX_CHARS)["text"]
    assert text == "a?b"
    assert text.encode("utf-8")


def test_caps_are_60_000_characters_direct_and_a_million_from_code() -> None:
    assert web.DIRECT_MAX_CHARS == 60_000
    assert web.CODE_MAX_CHARS == 1_000_000


def test_long_text_is_cut_at_the_character_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_net(monkeypatch, {"https://example.com/long": Page("a" * 250)})
    result = web.fetch_url("https://example.com/long", 100)
    assert (result["truncated"], result["text"]) == (True, "a" * 100)


def test_text_of_exactly_the_cap_is_not_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_net(monkeypatch, {"https://example.com/fits": Page("é" * 100)})
    result = web.fetch_url("https://example.com/fits", 100)
    assert (result["truncated"], result["text"]) == (False, "é" * 100)


def test_download_stops_at_the_byte_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    net = fake_net(monkeypatch, {"https://example.com/huge": Page(b"a" * 5_000_000)})
    result = web.fetch_url("https://example.com/huge", 1_000)
    assert (result["truncated"], result["text"]) == (True, "a" * 1_000)
    # Four bytes for each character, then no more than the chunk that crossed the line.
    assert net.responses[0].bytes_served <= 4 * 1_000 + web.CHUNK_BYTES
    assert net.responses[0].closed is True


def test_a_character_split_by_the_byte_cap_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    # Three bytes for each character and a cap of ten bytes: the fourth one is cut in two.
    fake_net(monkeypatch, {"https://example.com/wide": Page("€" * 14)})
    monkeypatch.setattr(web, "BYTES_PER_CHAR", 1)
    result = web.fetch_url("https://example.com/wide", 10)
    assert (result["truncated"], result["text"]) == (True, "€" * 3)


def test_direct_call_is_capped_for_the_context(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_net(monkeypatch, {"https://example.com/long": Page("a" * 200_000)})
    content, is_error = execute_client_tool("open_url", {"url": "https://example.com/long"})
    result = json.loads(content[0]["text"])
    assert is_error is False
    assert (result["truncated"], len(result["text"])) == (True, 60_000)


def test_call_from_code_gets_up_to_a_million_characters(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_net(monkeypatch, {"https://example.com/long": Page("a" * 1_200_000)})
    content, is_error = execute_client_tool(
        "open_url", {"url": "https://example.com/long"}, from_code=True
    )
    result = json.loads(content[0]["text"])
    assert is_error is False
    assert (result["truncated"], len(result["text"])) == (True, 1_000_000)

    fake_net(monkeypatch, {"https://example.com/long": Page("a" * 200_000)})
    content, _ = execute_client_tool(
        "open_url", {"url": "https://example.com/long"}, from_code=True
    )
    result = json.loads(content[0]["text"])
    assert (result["truncated"], len(result["text"])) == (False, 200_000)


# --- failures and time --------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        requests.ConnectionError("HTTPSConnectionPool(host='example.com'): secret detail"),
        requests.ConnectTimeout("secret detail"),
        requests.ReadTimeout("secret detail"),
        requests.exceptions.SSLError("secret detail"),
        requests.exceptions.ChunkedEncodingError("secret detail"),
        OSError("secret detail"),
    ],
)
def test_network_failure_is_a_tool_error_with_the_class_name_only(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    net = fake_net(monkeypatch, {"https://example.com/": error})
    message = refusal("https://example.com/")
    assert message == f"open_url failed ({type(error).__name__})"
    assert net.sessions_closed == 1


def test_lookup_failure_is_a_tool_error_with_the_class_name_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_net(monkeypatch, dns={})
    assert refusal("https://missing.example.com/") == "open_url failed (gaierror)"


def test_failure_while_reading_the_body_is_a_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    net = fake_net(monkeypatch, {"https://example.com/": Page("a" * 100_000)})

    def drop() -> None:
        raise requests.exceptions.ChunkedEncodingError("secret detail")

    net.on_chunk = drop
    assert refusal("https://example.com/") == "open_url failed (ChunkedEncodingError)"
    assert net.responses[0].closed is True


def test_tool_reports_refusals_and_failures_as_error_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_net(monkeypatch, {"https://example.com/": requests.ConnectionError("secret detail")})
    content, is_error = execute_client_tool("open_url", {"url": "https://example.com/"})
    assert (content, is_error) == (
        [{"type": "text", "text": "open_url failed (ConnectionError)"}],
        True,
    )
    content, is_error = execute_client_tool(
        "open_url", {"url": "http://169.254.169.254/"}, from_code=True
    )
    assert is_error is True
    assert "public" in content[0]["text"]
    assert execute_client_tool("open_url", {})[1] is True


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def monotonic(self) -> float:
        return self.now


def test_timeouts_shrink_to_what_is_left_of_the_minute(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    monkeypatch.setattr(web, "time", SimpleNamespace(monotonic=clock.monotonic))
    net = fake_net(
        monkeypatch,
        {
            "https://example.com/a": Page(status=302, location="/b"),
            "https://example.com/b": Page("ok"),
        },
    )
    real_get = net.get

    waits = iter([55.0, 0.0])

    def slow_get(url: str, **kwargs: Any) -> FakeResponse:  # noqa: ANN401
        response = real_get(url, **kwargs)
        clock.now += next(waits)
        return response

    monkeypatch.setattr(net, "get", slow_get)
    web.fetch_url("https://example.com/a", web.DIRECT_MAX_CHARS)
    assert [kwargs["timeout"] for kwargs in net.kwargs] == [(10.0, 30.0), (5.0, 5.0)]


def test_call_that_runs_past_a_minute_is_stopped_between_hops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = Clock()
    monkeypatch.setattr(web, "time", SimpleNamespace(monotonic=clock.monotonic))
    net = fake_net(
        monkeypatch,
        {
            "https://example.com/a": Page(status=302, location="/b"),
            "https://example.com/b": Page("ok"),
        },
    )
    real_get = net.get

    def slow_get(url: str, **kwargs: Any) -> FakeResponse:  # noqa: ANN401
        response = real_get(url, **kwargs)
        clock.now += 61.0
        return response

    monkeypatch.setattr(net, "get", slow_get)
    assert refusal("https://example.com/a") == "open_url took longer than 60 s"
    assert len(net.requests) == 1


def test_call_that_runs_past_a_minute_is_stopped_while_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = Clock()
    monkeypatch.setattr(web, "time", SimpleNamespace(monotonic=clock.monotonic))
    net = fake_net(monkeypatch, {"https://example.com/slow": Page("a" * 10 * web.CHUNK_BYTES)})

    def tick() -> None:
        clock.now += 25.0

    net.on_chunk = tick
    assert refusal("https://example.com/slow") == "open_url took longer than 60 s"
    assert net.responses[0].bytes_served <= 3 * web.CHUNK_BYTES
    assert net.responses[0].closed is True


def test_tool_has_its_own_deadline_of_a_minute() -> None:
    assert CLIENT_TOOLS["open_url"].deadline_s == web.TOTAL_TIMEOUT_S == 60.0


# --- the real session ---------------------------------------------------------


def test_session_ignores_the_environment_and_keeps_no_cookies() -> None:
    session = web.open_session({})
    try:
        assert session.trust_env is False
        assert session.auth is None
        assert session.proxies == {}
        assert session.cookies.get_policy().is_not_allowed("example.com") is True
        assert session.cookies.get_policy().is_not_allowed("www.example.com") is True
    finally:
        session.close()


def test_user_agent_is_a_generic_client_name() -> None:
    session = web.open_session({})
    try:
        assert session.headers["User-Agent"] == web.USER_AGENT == "research-agent/1.0"
    finally:
        session.close()


def test_resolver_returns_every_address_once(monkeypatch: pytest.MonkeyPatch) -> None:
    def getaddrinfo(host: str, port: object, **kwargs: Any) -> list[tuple[Any, ...]]:  # noqa: ANN401
        assert (host, port) == ("example.com", None)
        assert kwargs == {"type": socket.SOCK_STREAM}
        return [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (PUBLIC_V6, 0, 0, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (PUBLIC_V4, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (PUBLIC_V4, 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", 0)),
        ]

    monkeypatch.setattr(web.socket, "getaddrinfo", getaddrinfo)
    assert web.resolve_host("example.com") == [PUBLIC_V6, PUBLIC_V4, "10.0.0.1"]


def _prepared(url: str) -> requests.PreparedRequest:
    return requests.Request("GET", url).prepare()


def test_adapter_connects_to_the_pinned_address_and_verifies_the_name() -> None:
    session = web.open_session({"example.com": PUBLIC_V4})
    try:
        adapter = session.get_adapter("https://example.com/")
        pool = adapter.get_connection_with_tls_context(_prepared("https://example.com/a"), True)
        assert (pool.scheme, pool.host, pool.port) == ("https", PUBLIC_V4, 443)
        assert pool.conn_kw["server_hostname"] == "example.com"
        assert pool.assert_hostname == "example.com"
        assert pool.cert_reqs == "CERT_REQUIRED"
    finally:
        session.close()


def test_adapter_pins_plain_http_too() -> None:
    session = web.open_session({"example.com": PUBLIC_V4})
    try:
        adapter = session.get_adapter("http://example.com/")
        assert type(adapter) is type(session.get_adapter("https://example.com/"))
        pool = adapter.get_connection_with_tls_context(_prepared("http://example.com/a"), True)
        assert (pool.scheme, pool.host, pool.port) == ("http", PUBLIC_V4, 80)
    finally:
        session.close()


def test_adapter_refuses_a_host_that_was_not_checked() -> None:
    session = web.open_session({"example.com": PUBLIC_V4})
    try:
        adapter = session.get_adapter("https://other.example.com/")
        with pytest.raises(requests.exceptions.InvalidURL):
            adapter.get_connection_with_tls_context(_prepared("https://other.example.com/"), True)
    finally:
        session.close()


@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("https://example.com/a", "example.com"),
        ("http://example.com:443/a", "example.com:443"),
        (f"https://[{PUBLIC_V6}]/a", f"[{PUBLIC_V6}]"),
    ],
)
def test_adapter_sends_the_name_as_the_host_header(url: str, host: str) -> None:
    session = web.open_session({})
    try:
        request = _prepared(url)
        session.get_adapter(url).add_headers(request)
        assert request.headers["Host"] == host
    finally:
        session.close()


class _UnreadableBody:
    """A response body that fails the test as soon as anything reads it."""

    def __init__(self) -> None:
        self.closed = False

    def stream(self, *args: object, **kwargs: object) -> Iterator[bytes]:
        raise AssertionError("the body of a redirect was read")

    read = stream

    def close(self) -> None:
        self.closed = True

    def release_conn(self) -> None:
        pass


class _RedirectingAdapter(requests.adapters.BaseAdapter):
    def send(
        self,
        request: requests.PreparedRequest,
        **kwargs: Any,  # noqa: ANN401
    ) -> requests.Response:
        response = requests.Response()
        response.status_code = 302
        response.headers["Location"] = "https://example.com/next"
        response.url = request.url or ""
        response.request = request
        response.raw = _UnreadableBody()
        return response

    def close(self) -> None:
        pass


def test_session_leaves_the_body_of_a_redirect_unread() -> None:
    session = web.open_session({"example.com": PUBLIC_V4})
    session.mount("https://", _RedirectingAdapter())
    try:
        response = session.get("https://example.com/", stream=True, allow_redirects=False)
        assert response.status_code == 302
        assert response.headers["Location"] == "https://example.com/next"
    finally:
        session.close()

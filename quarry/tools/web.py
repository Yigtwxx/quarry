"""open_url: read a URL the agent built itself, from the public internet only."""

import codecs
import http.cookiejar
import ipaddress
import json
import re
import socket
import time
from collections.abc import Mapping
from typing import Any
from urllib.parse import SplitResult, urljoin, urlsplit, urlunsplit

import requests
from pydantic import BaseModel, Field
from requests.adapters import HTTPAdapter

from quarry.config import BLOCKED_DOMAINS
from quarry.tools.errors import ToolError

OPEN_URL_DESCRIPTION = (
    "GET a URL you built yourself (an API query, a data file, an archived copy, an old page "
    "version) and get its text. Call it from code_execution: "
    '`page = json.loads(await open_url({"url": url}))`. The result is JSON with status, url '
    "(after redirects), content_type, truncated and text. HTTP error statuses come back as "
    "results. Text formats only; for URLs found by web_search or on a page, and for PDFs, use "
    "web_fetch."
)
USER_AGENT = "research-agent/1.0"
ALLOWED_PORTS = (80, 443)
MAX_REDIRECTS = 5
CONNECT_TIMEOUT_S = 10.0
READ_TIMEOUT_S = 30.0
TOTAL_TIMEOUT_S = 60.0  # one call, every redirect and the download included
DIRECT_MAX_CHARS = 60_000  # a direct call puts the text into the context
CODE_MAX_CHARS = 1_000_000  # a call from code hands it to the script
BYTES_PER_CHAR = 4  # the most UTF-8 needs, so the byte cap never cuts below the character cap
CHUNK_BYTES = 16_384

WEB_FETCH_HINT = "; try web_fetch for this URL"

_DEFAULT_PORTS = {"http": 80, "https": 443}
_REDIRECT_STATUSES = (301, 302, 303, 307, 308)
_TEXT_SUBTYPES = frozenset(
    {
        "json",
        "xml",
        "csv",
        "javascript",
        "x-javascript",
        "ecmascript",
        "yaml",
        "x-yaml",
        "ndjson",
        "x-ndjson",
        "x-bibtex",
    }
)
_TEXT_SUFFIXES = ("+json", "+xml", "+yaml")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_LABEL_RE = re.compile(r"[a-z0-9_](?:[a-z0-9_-]{0,61}[a-z0-9_])?")
_NUMBER_RE = re.compile(r"[0-9]+|0x[0-9a-f]*")
_CHARSET_RE = re.compile(r";\s*charset\s*=\s*\"?([^\";\s]+)", re.IGNORECASE)

_NAT64 = ipaddress.ip_network("64:ff9b::/96")

type _Address = ipaddress.IPv4Address | ipaddress.IPv6Address


class OpenUrlInput(BaseModel):
    url: str = Field(description="http or https URL to GET.")


def _is_public(address: _Address) -> bool:
    """True for an address on the public internet: not loopback, private, link-local,
    carrier NAT, multicast or reserved, which leaves out the cloud metadata addresses too."""
    if address in _NAT64:
        # What a DNS64 resolver hands out for an IPv4 host: judge the IPv4 address inside.
        # (ipaddress already does that for the IPv4-mapped form, ::ffff:a.b.c.d.)
        address = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
    return address.is_global and not (
        address.is_multicast
        or address.is_reserved
        or address.is_loopback
        or address.is_link_local
        or address.is_unspecified
        or (isinstance(address, ipaddress.IPv6Address) and address.is_site_local)
    )


def _parse_address(text: str) -> _Address | None:
    """The address written in text, or None. A zone id ("fe80::1%en0") is not accepted."""
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.scope_id is not None:
        return None
    return address


def _normalise_name(host: str) -> str:
    """A DNS name in the one spelling everything else compares and uses: IDNA-encoded,
    lower case, without the trailing dot. Raises ToolError for anything that is not a name."""
    try:
        # Nameprep folds full-width letters and the other dots to their ASCII forms.
        name = host.encode("idna").decode("ascii").lower()
    except UnicodeError:
        raise ToolError("the URL's host is not a valid name") from None
    name = name.removesuffix(".")
    labels = name.split(".")
    if len(name) > 253 or not all(_LABEL_RE.fullmatch(label) for label in labels):
        raise ToolError("the URL's host is not a valid name")
    if _NUMBER_RE.fullmatch(labels[-1]) and _parse_address(name) is None:
        # "127.1", "2130706433", "0x7f.0.0.1": spellings of an address that only some
        # resolvers read as one.
        raise ToolError("the URL's host is not a valid name or address")
    return name


def is_blocked(host: str) -> bool:
    return any(host == domain or host.endswith(f".{domain}") for domain in BLOCKED_DOMAINS)


def _check_url(url: str) -> tuple[str, str]:
    """(URL to request, its host) for a URL that may be opened. Raises ToolError otherwise.

    The URL that comes back is rebuilt from the checked parts, with the host normalised and
    the fragment dropped, so what gets requested is exactly what was checked.
    """
    url = url.strip()
    if _CONTROL_RE.search(url):
        raise ToolError("the URL contains control characters")
    try:
        parts: SplitResult = urlsplit(url)
        port = parts.port
        raw_host = parts.hostname
    except ValueError:
        raise ToolError("not a valid URL: only http and https URLs on ports 80 and 443") from None
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not raw_host:
        raise ToolError("only http and https URLs are opened")
    if "@" in parts.netloc:
        raise ToolError("URLs with a user name or password are not opened")
    if port is not None and port not in ALLOWED_PORTS:
        raise ToolError("only ports 80 and 443 are opened")

    if parts.netloc.startswith("["):
        address = _parse_address(raw_host)
        if address is None or address.version != 6:
            raise ToolError("the URL's host is not a valid address")
        host, netloc = str(address), f"[{address}]"
    else:
        host = netloc = _normalise_name(raw_host)
    if is_blocked(host):
        raise ToolError(f"{host} is a blocked domain")
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        netloc = f"{netloc}:{port}"
    return urlunsplit((scheme, netloc, parts.path or "/", parts.query, "")), host


def resolve_host(host: str) -> list[str]:
    """Every address the name resolves to, in the resolver's order."""
    infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(str(info[4][0]) for info in infos))


def _public_addresses(host: str) -> list[str]:
    """The addresses to connect to for host. Raises ToolError unless all of them are public."""
    literal = _parse_address(host)
    candidates = [host] if literal is not None else resolve_host(host)
    addresses = [_parse_address(candidate) for candidate in candidates]
    if not addresses or not all(a is not None and _is_public(a) for a in addresses):
        raise ToolError(f"{host} is not a public internet host")
    return [str(address) for address in addresses]


class _PinnedAdapter(HTTPAdapter):
    """Connects to the address that was checked for a host, not to a second DNS answer.

    The name is still what TLS verifies and what goes out as SNI and as the Host header.
    """

    def __init__(self, pins: Mapping[str, str]) -> None:
        self._pins = pins
        super().__init__()

    def get_connection_with_tls_context(
        self,
        request: requests.PreparedRequest,
        verify: bool | str | None,
        proxies: Mapping[str, str] | None = None,
        cert: tuple[str, str] | str | None = None,
    ) -> Any:  # noqa: ANN401
        host_params, pool_kwargs = self.build_connection_pool_key_attributes(request, verify, cert)
        host = host_params["host"]
        address = self._pins.get(host)
        if address is None:
            raise requests.exceptions.InvalidURL("no checked address for this host")
        if host_params["scheme"] == "https":
            pool_kwargs["server_hostname"] = host
            pool_kwargs["assert_hostname"] = host
        host_params["host"] = address
        return self.poolmanager.connection_from_host(**host_params, pool_kwargs=pool_kwargs)

    def add_headers(self, request: requests.PreparedRequest, **kwargs: Any) -> None:  # noqa: ANN401
        request.headers["Host"] = urlsplit(request.url).netloc


class _Session(requests.Session):
    """Leaves redirects alone. requests prepares the next request even when it is told not to
    follow one, and reads the whole body of the redirect to do it, however large."""

    def get_redirect_target(self, resp: requests.Response) -> str | None:
        return None


def open_session(pins: Mapping[str, str]) -> requests.Session:
    """A session for one call: no cookies, no credentials, nothing from the environment.

    pins maps each host to the checked address its connections go to.
    """
    session = _Session()
    session.trust_env = False  # no proxy variables, no .netrc, no CA bundle variables
    session.headers["User-Agent"] = USER_AGENT
    session.cookies.set_policy(http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))
    adapter = _PinnedAdapter(pins)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def _media_type(header: str | None) -> str:
    return (header or "").partition(";")[0].strip().lower()


def _is_text(media_type: str) -> bool:
    main, _, subtype = media_type.partition("/")
    return main == "text" or subtype in _TEXT_SUBTYPES or subtype.endswith(_TEXT_SUFFIXES)


def _charset(header: str | None) -> str:
    """The declared charset if Python can decode text with it, else UTF-8."""
    match = _CHARSET_RE.search(header or "")
    if match is not None:
        try:
            "a".encode(match.group(1))  # an empty string would not even look the codec up
            return match.group(1)
        except (LookupError, ValueError):
            pass  # unknown, or a codec that is not a text encoding
    return "utf-8"


def _redirect_target(response: requests.Response, url: str) -> str | None:
    location = response.headers.get("Location")
    if response.status_code not in _REDIRECT_STATUSES or not location:
        return None
    try:
        # Header values are decoded as Latin-1; servers that send raw UTF-8 mean UTF-8.
        location = location.encode("latin-1").decode("utf-8")
    except UnicodeError:
        pass
    return urljoin(url, location)


class _Deadline:
    def __init__(self) -> None:
        self._end = time.monotonic() + TOTAL_TIMEOUT_S

    def left(self) -> float:
        left = self._end - time.monotonic()
        if left <= 0:
            raise ToolError(f"open_url took longer than {TOTAL_TIMEOUT_S:g} s")
        return left


def _get(
    session: requests.Session, pins: dict[str, str], url: str, host: str, deadline: _Deadline
) -> requests.Response:
    """GET url from the first of the host's checked addresses that accepts a connection."""

    def get_from(address: str) -> requests.Response:
        pins[host] = address
        left = deadline.left()
        return session.get(
            url,
            stream=True,
            allow_redirects=False,
            timeout=(min(CONNECT_TIMEOUT_S, left), min(READ_TIMEOUT_S, left)),
        )

    *others, last = _public_addresses(host)
    for address in others:
        try:
            return get_from(address)
        except requests.ConnectionError:
            continue
    return get_from(last)


def _read_text(
    response: requests.Response, max_chars: int, deadline: _Deadline
) -> tuple[str, bool]:
    """(text, truncated): the body, read up to the byte cap and cut at max_chars."""
    max_bytes = max_chars * BYTES_PER_CHAR
    chunks: list[bytes] = []
    size = 0
    for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
        deadline.left()
        chunks.append(chunk)
        size += len(chunk)
        if size > max_bytes:
            break
    cut = size > max_bytes
    decoder = codecs.getincrementaldecoder(_charset(response.headers.get("Content-Type")))
    # Not final after a cut: a character split by the byte cap is dropped, not replaced.
    text = decoder(errors="replace").decode(b"".join(chunks)[:max_bytes], final=not cut)
    # Some codecs can produce lone surrogates, which no request body can carry.
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    return text[:max_chars], cut or len(text) > max_chars


def _fetch(
    session: requests.Session, pins: dict[str, str], url: str, max_chars: int
) -> dict[str, Any]:
    deadline = _Deadline()
    for _hop in range(MAX_REDIRECTS + 1):
        url, host = _check_url(url)
        response = _get(session, pins, url, host, deadline)
        try:
            target = _redirect_target(response, url)
            if target is None:
                media_type = _media_type(response.headers.get("Content-Type"))
                text, truncated = "", False
                if _is_text(media_type):
                    text, truncated = _read_text(response, max_chars, deadline)
                elif response.status_code < 400:
                    raise ToolError(
                        f"open_url reads text only (content type: {media_type or 'none'})"
                        + WEB_FETCH_HINT
                    )
                return {
                    "status": response.status_code,
                    "url": url,
                    "content_type": media_type,
                    "truncated": truncated,
                    "text": text,
                }
        finally:
            response.close()
        url = target
    raise ToolError(f"more than {MAX_REDIRECTS} redirects")


def fetch_url(url: str, max_chars: int) -> dict[str, Any]:
    """GET url and return status, final url, content_type, truncated and text.

    Every hop, redirects included, must be an http(s) URL on port 80 or 443, without
    credentials, outside the blocked domains, on a host whose addresses are all public.
    Raises ToolError for a URL that may not be opened and for network failures.
    """
    pins: dict[str, str] = {}
    session = open_session(pins)
    try:
        return _fetch(session, pins, url, max_chars)
    except (requests.RequestException, OSError) as exc:
        # class name only: messages carry URLs, addresses and raw response data
        raise ToolError(f"open_url failed ({type(exc).__name__})") from exc
    finally:
        session.close()


def _run(args: BaseModel, max_chars: int) -> list[dict[str, Any]]:
    assert isinstance(args, OpenUrlInput)
    result = fetch_url(args.url, max_chars)
    return [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]


def run_open_url(args: BaseModel) -> list[dict[str, Any]]:
    return _run(args, DIRECT_MAX_CHARS)


def run_open_url_from_code(args: BaseModel) -> list[dict[str, Any]]:
    return _run(args, CODE_MAX_CHARS)

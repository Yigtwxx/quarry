import re

# The words, with whatever emphasis opens right before them or closes before the colon.
_MARKER = re.compile(r"(?P<open>[*_`]*)final answer(?P<close>[*_`]*):", re.IGNORECASE)
# What may stand before a marker that opens its line: headings, quotes, bullets, numbering.
_DECORATION = re.compile(r"(?:[\s#>*_`-]|\d+\.)*")
_THOUSANDS = re.compile(r"^\d{1,3}(,\d{3})+(\.\d+)?$")
_WRAPPERS = ("**", "`", '"', "'")
_SENTENCE_WORDS = 4  # from this length on, an answer without commas can be a full sentence


def _marked_answer(text: str) -> str | None:
    """The text after the FINAL ANSWER: marker, without the marker's own markdown, or None.

    The last line that opens with the marker counts. A marker in the middle of a line is
    used only when no line opens with one.
    """
    lines = text.splitlines()
    found: tuple[int, re.Match[str]] | None = None
    opens_line = False
    for index, line in enumerate(lines):
        match = _MARKER.search(line)
        if match is None:
            continue
        opens = _DECORATION.fullmatch(line, 0, match.start()) is not None
        if opens or not opens_line:
            found = (index, match)
            opens_line = opens_line or opens
    if found is None:
        return None
    index, match = found
    # Emphasis that opened before the marker and is still open at the colon ("**FINAL
    # ANSWER:") closes once: right after the colon or after the answer. Only that run is
    # removed, so a "*" or "_" that belongs to the answer stays.
    run = "" if match["close"] else match["open"]
    closers = (run, run[::-1]) if run else ()
    rest = lines[index][match.end() :]
    closer = next((c for c in closers if rest.startswith(c)), None)
    if closer is not None:
        rest, closers = rest[len(closer) :], ()
    rest = rest.strip()
    if not rest:
        # Marker alone on its line: the answer is on the next non-empty line.
        rest = next((line.strip() for line in lines[index + 1 :] if line.strip()), "")
    # The closing run may sit before a final period. An answer that also begins with the
    # run is wrapped in emphasis of its own, and that is left alone.
    period = "." if rest.endswith(".") else ""
    body = rest.removesuffix(period)
    closer = next((c for c in closers if body.endswith(c) and not body.startswith(c)), None)
    if closer is not None:
        rest = body[: -len(closer)].strip() + period
    return rest or None


def extract_final_answer(text: str) -> str | None:
    """Return the answer given on the last FINAL ANSWER: line, or None."""
    return _marked_answer(text)


def _strip_wrappers(value: str) -> str:
    changed = True
    while changed:
        changed = False
        for wrapper in _WRAPPERS:
            size = len(wrapper)
            if len(value) >= 2 * size and value.startswith(wrapper) and value.endswith(wrapper):
                value = value[size:-size].strip()
                changed = True
    return value


def _is_sentence(value: str) -> bool:
    return "," not in value and len(value.split()) >= _SENTENCE_WORDS


def normalize_answer(raw: str) -> str:
    """Clean up a raw answer so it is ready to submit."""
    value = (_marked_answer(raw) or "") if _MARKER.search(raw) else raw
    value = _strip_wrappers(value.strip())

    if value.endswith(".") and not _is_sentence(value):
        value = value[:-1]
    value = _strip_wrappers(value.strip())

    if _THOUSANDS.match(value):
        value = value.replace(",", "")
    elif "," in value:
        # Some questions ask for a list without spaces, so a list written that way stays so.
        separator = ", " if re.search(r",\s", value) else ","
        items = (item.strip() for item in value.split(","))
        value = separator.join(item for item in items if item)

    return re.sub(r"\s+", " ", value).strip()

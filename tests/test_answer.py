import pytest

from quarry.answer import extract_final_answer, normalize_answer


def test_extract_takes_last_final_answer_line() -> None:
    text = "FINAL ANSWER: 3\nWait, recount.\nFINAL ANSWER: 4\nThat is my answer."
    assert extract_final_answer(text) == "4"


def test_extract_is_case_insensitive_and_strips() -> None:
    assert extract_final_answer("reasoning...\nfinal answer:   Paris  ") == "Paris"


def test_extract_returns_none_without_marker() -> None:
    assert extract_final_answer("I think it is Paris.") is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Paris. ", "Paris"),
        ("FINAL ANSWER: 42", "42"),
        ('"Rd8#"', "Rd8#"),
        ("`b, e`", "b, e"),
        ("**Saint Petersburg**", "Saint Petersburg"),
        ("17,000", "17000"),
        ("1,234.5", "1234.5"),
        ("a,b ,  c", "a, b, c"),
        ("St. Petersburg", "St. Petersburg"),
        ("3.14", "3.14"),
        ("", ""),
    ],
)
def test_normalize_answer(raw: str, expected: str) -> None:
    assert normalize_answer(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("**Paris**.", "Paris"),
        ('"Rd8#".', "Rd8#"),
        ("Paris .", "Paris"),
        ("a, b,", "a, b"),
        ("17,000.", "17000"),
        ('**"x"**', "x"),
    ],
)
def test_normalize_answer_edge_cases(raw: str, expected: str) -> None:
    assert normalize_answer(raw) == expected


def test_extract_uses_next_line_when_marker_is_alone() -> None:
    assert extract_final_answer("FINAL ANSWER:\nParis") == "Paris"


def test_extract_returns_none_for_empty_marker() -> None:
    assert extract_final_answer("FINAL ANSWER:   ") is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1/2,3/4,5/6", "1/2,3/4,5/6"),
        ("red,green,", "red,green"),
        ("red,green.", "red,green"),
    ],
)
def test_normalize_keeps_a_list_written_without_spaces(raw: str, expected: str) -> None:
    assert normalize_answer(raw) == expected


def test_normalize_keeps_the_period_of_a_full_sentence() -> None:
    sentence = "The quick brown fox jumps over the lazy dog."
    assert normalize_answer(f"**{sentence}**") == sentence


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("New York City.", "New York City"),
        ("red, green, blue, white.", "red, green, blue, white"),
    ],
)
def test_normalize_drops_the_period_of_short_answers_and_lists(raw: str, expected: str) -> None:
    assert normalize_answer(raw) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("**FINAL ANSWER:** Lima", "Lima"),
        ("**FINAL ANSWER: Lima**", "Lima"),
        ("**FINAL ANSWER:**\nLima", "Lima"),
        ("**FINAL ANSWER**: Lima", "Lima"),
        ("__Final Answer:__ 12", "12"),
        ("*FINAL ANSWER:* 12", "12"),
        ("`FINAL ANSWER: b, e`", "b, e"),
        ("**_FINAL ANSWER:_** Lima", "Lima"),
        ("**FINAL ANSWER:\nLima**", "Lima"),
        ("### FINAL ANSWER: 7", "7"),
        ("> **Final answer:** Lima", "Lima"),
        ("- **FINAL ANSWER**: Lima", "Lima"),
        ("2. FINAL ANSWER: Lima", "Lima"),
    ],
)
def test_extract_drops_the_markdown_around_the_marker(text: str, expected: str) -> None:
    assert extract_final_answer(text) == expected
    assert normalize_answer(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("FINAL ANSWER: 3 * 4", "3 * 4"),
        ("FINAL ANSWER: __init__", "__init__"),
        ("FINAL ANSWER: a*b*", "a*b*"),
        ("**FINAL ANSWER:** snake_case_name_", "snake_case_name_"),
        ("**FINAL ANSWER:** a*b**", "a*b**"),
        ("**FINAL ANSWER**: 2**", "2**"),
        ("* FINAL ANSWER: 5*", "5*"),
        ("*FINAL ANSWER: x*y*", "x*y"),
    ],
)
def test_extract_keeps_markdown_characters_that_belong_to_the_answer(
    text: str, expected: str
) -> None:
    assert extract_final_answer(text) == expected


def test_extract_leaves_an_answer_with_its_own_emphasis_to_normalize() -> None:
    text = "**FINAL ANSWER: **Lima**"
    assert extract_final_answer(text) == "**Lima**"
    assert normalize_answer(text) == "Lima"


def test_extract_finds_the_closing_emphasis_before_a_final_period() -> None:
    text = "**FINAL ANSWER: Lima**."
    assert extract_final_answer(text) == "Lima."
    assert normalize_answer(text) == "Lima"


def test_extract_prefers_the_last_line_that_starts_with_the_marker() -> None:
    text = "FINAL ANSWER: Lima\nI gave the final answer: above, with my sources."
    assert extract_final_answer(text) == "Lima"
    assert normalize_answer(text) == "Lima"


def test_extract_falls_back_to_a_marker_inside_a_line() -> None:
    text = "First I thought the final answer: Quito\nSo the **FINAL ANSWER: Lima**"
    assert extract_final_answer(text) == "Lima"


def test_extract_returns_none_for_a_bold_marker_with_nothing_after_it() -> None:
    assert extract_final_answer("**FINAL ANSWER:**") is None
    assert normalize_answer("**FINAL ANSWER:**") == ""


def test_normalize_agrees_with_extract_on_several_lines() -> None:
    text = "FINAL ANSWER: 3\nWait, recount.\n**FINAL ANSWER:** 1,204."
    assert normalize_answer(text) == normalize_answer(extract_final_answer(text) or "") == "1204"

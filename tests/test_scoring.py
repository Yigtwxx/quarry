import pytest

from quarry.scoring import question_scorer, strict_match


@pytest.mark.parametrize(
    ("pred", "truth", "ok"),
    [
        ("17000", "17000", True),
        ("$17,000", "17000", True),
        ("17000.0", "17000", True),
        ("Paris", "paris", True),
        ("Right", "right.", True),
        ("St. Petersburg", "Saint Petersburg", False),
        ("b, e", "b,e", True),
        ("b, e, f", "b,e", False),
        ("3, 4", "3;4", True),
        ("abc", "17", False),
        ("3, x", "3;4", False),
        ("12", "1,2", False),
        ("1, 2", "1,2", True),
        ("17,000.00", "17000", True),
        ("1.5%", "1.5%", True),
        ("inf", "5", False),
        ("", "5", False),
        ("ab, c", "a.b,c", False),
    ],
)
def test_question_scorer(pred: str, truth: str, ok: bool) -> None:
    assert question_scorer(pred, truth) is ok


def test_strict_match() -> None:
    assert strict_match("**Paris**", " Paris ")
    assert not strict_match("Paris", "paris")

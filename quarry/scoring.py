import re
import string

from quarry.answer import normalize_answer


def _parse_truth(value: str) -> float | None:
    # The ground truth is parsed as is: "1,2" is a list, not 12.
    try:
        return float(value)
    except ValueError:
        return None


def _normalize_number(value: str) -> float:
    # Only the prediction is cleaned. An unparseable one becomes inf and never matches.
    cleaned = value
    for unit in ("$", "%", ","):
        cleaned = cleaned.replace(unit, "")
    try:
        return float(cleaned)
    except ValueError:
        return float("inf")


def _normalize_str(value: str, remove_punct: bool = True) -> str:
    no_space = re.sub(r"\s", "", value).lower()
    if remove_punct:
        return no_space.translate(str.maketrans("", "", string.punctuation))
    return no_space


def question_scorer(model_answer: str, ground_truth: str) -> bool:
    """Official GAIA scoring: number, list or string comparison."""
    truth_number = _parse_truth(ground_truth)
    if truth_number is not None:
        return _normalize_number(model_answer) == truth_number

    if any(sep in ground_truth for sep in (",", ";")):
        pred_items = re.split(r"[,;]", model_answer)
        truth_items = re.split(r"[,;]", ground_truth)
        if len(pred_items) != len(truth_items):
            return False
        for pred, truth in zip(pred_items, truth_items, strict=True):
            item_number = _parse_truth(truth)
            if item_number is not None:
                if _normalize_number(pred) != item_number:
                    return False
            elif _normalize_str(pred, False) != _normalize_str(truth, False):
                return False
        return True

    return _normalize_str(model_answer) == _normalize_str(ground_truth)


def strict_match(model_answer: str, ground_truth: str) -> bool:
    return normalize_answer(model_answer) == ground_truth.strip()

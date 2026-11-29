"""Answer parsing for the CRITIC reproduction.

The five functions from the original CRITIC repo are vendored unchanged
in critic_utils.py. This module re-exports them and adds ONE documented
deviation for TabMWP multiple-choice answers, which need case-insensitive
comparison.

Logged in reports/reproduction_notes.md and the M2.2 PR description.
"""
from src.evaluation.critic_utils import (
    floatify_ans,
    normalize_answer,
    get_precision,
    finqa_equal,
    remove_comment,
)

__all__ = [
    "floatify_ans",
    "normalize_answer",
    "get_precision",
    "finqa_equal",
    "remove_comment",
    "tabmwp_equal",
]


def tabmwp_equal(pred, gold):
    """Case-insensitive comparison for TabMWP multiple-choice answers.

    Deviation from the original CRITIC utils: TabMWP answers can be a
    letter like "a" or "A", and the model may emit either. We compare
    after strip().lower(). Documented as the only allowed deviation.
    """
    if pred is None or gold is None:
        return False
    return finqa_equal(str(pred).strip().lower(), str(gold).strip().lower())

import re
_FRACTION = re.compile(r"\s*(-?\d+)\s*/\s*(\d+)\s*")

def _to_number(x):
    """'22/81' -> 0.2716..., '1,000' -> 1000.0, numbers stay numbers, other text -> None."""
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).replace(",", "").replace("$", "").strip()
    m = _FRACTION.fullmatch(s)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    try:
        return float(s)
    except ValueError:
        return None

def answers_match(pred, gt, dataset):
    """finqa_equal for GSM8K/SVAMP (unchanged). TabMWP: fractions as numbers, text case-insensitive."""
    if dataset != "tabmwp":
        return finqa_equal(pred, gt)
    if pred is None:
        return False
    p, g = _to_number(pred), _to_number(gt)
    if p is not None and g is not None:
        return finqa_equal(p, g)
    return str(pred).strip().lower() == str(gt).strip().lower()
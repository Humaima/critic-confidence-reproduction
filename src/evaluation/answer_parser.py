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
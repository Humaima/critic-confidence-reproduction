"""Unit tests for the confidence gate. No GPU: MockLLM / SequenceLLM bypass the model."""
import pytest

from src.methods.confidence_gate import (
    ConfidenceGate,
    confidence_from_logprobs,
)


class MockLLM:
    def __init__(self, logprobs):
        self.logprobs = dict(logprobs)

    def option_logprobs(self, prompt, options):
        return dict(self.logprobs)


class SequenceLLM:
    """Returns logprobs in sequence (one per call)."""

    def __init__(self, sequence):
        self.sequence = list(sequence)
        self.calls = 0

    def option_logprobs(self, prompt, options):
        result = self.sequence[self.calls % len(self.sequence)]
        self.calls += 1
        return dict(result)


SAMPLE = {"question": "What is 2+2?", "table": None, "table_title": None}


def test_confidence_absolute_a():
    lp = {"A": 0.0, "B": -50.0, "C": -50.0, "D": -50.0}
    assert confidence_from_logprobs(lp) == pytest.approx(1.0, abs=1e-6)


def test_confidence_absolute_d():
    lp = {"A": -50.0, "B": -50.0, "C": -50.0, "D": 0.0}
    assert confidence_from_logprobs(lp) == pytest.approx(0.0, abs=1e-6)


def test_confidence_uniform():
    lp = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
    assert confidence_from_logprobs(lp) == pytest.approx(0.5, abs=1e-6)


def test_confidence_monotonic():
    weak = {"A": -1.0, "B": -1.0, "C": -1.0, "D": -1.0}
    strong = {"A": 0.0, "B": -2.0, "C": -2.0, "D": -2.0}
    assert confidence_from_logprobs(strong) > confidence_from_logprobs(weak)


def make_gate(lp=None, margin=0.0, skip=None):
    return ConfidenceGate(
        MockLLM(lp or {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}),
        accept_margin=margin,
        skip_threshold=skip,
        few_shot="",
    )


def test_rule1_revision_crashed():
    gate = make_gate()
    accept, c_old, c_new, rule = gate.decide(
        SAMPLE, ("answer = 4", "Done", 4), ("answer = x", "NameError", None)
    )
    assert accept is False
    assert c_old is None and c_new is None
    assert rule == "revision_crashed"


def test_rule2_revision_fixes_crash():
    gate = make_gate()
    accept, c_old, c_new, rule = gate.decide(
        SAMPLE, ("answer = x", "NameError", None), ("answer = 4", "Done", 4)
    )
    assert accept is True
    assert rule == "revision_fixed_crash"


def test_rule3_same_answer():
    gate = make_gate()
    accept, c_old, c_new, rule = gate.decide(
        SAMPLE, ("answer = 4", "Done", 4), ("answer = 2 + 2", "Done", 4)
    )
    assert accept is True
    assert rule == "same_answer"


def test_rule4_margin_zero_accepts_equal():
    gate = make_gate({"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}, margin=0.0)
    accept, c_old, c_new, rule = gate.decide(
        SAMPLE, ("answer = 5", "Done", 5), ("answer = 4", "Done", 4)
    )
    assert accept is True
    assert c_old == pytest.approx(c_new)
    assert rule == "margin"


def test_rule4_margin_rejects_when_insufficient():
    gate = make_gate({"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}, margin=0.5)
    accept, c_old, c_new, rule = gate.decide(
        SAMPLE, ("answer = 5", "Done", 5), ("answer = 4", "Done", 4)
    )
    assert accept is False
    assert rule == "margin"


def test_rule4_margin_accepts_when_clearly_wins():
    low = {"A": -50.0, "B": -50.0, "C": -50.0, "D": 0.0}
    high = {"A": 0.0, "B": -50.0, "C": -50.0, "D": -50.0}
    gate = ConfidenceGate(SequenceLLM([high, low]), accept_margin=0.5, few_shot="")
    accept, c_old, c_new, rule = gate.decide(
        SAMPLE, ("answer = 5", "Done", 5), ("answer = 4", "Done", 4)
    )
    assert accept is True
    assert c_new == pytest.approx(1.0, abs=1e-6)
    assert c_old == pytest.approx(0.0, abs=1e-6)


def test_skip_disabled():
    gate = make_gate(skip=None)
    assert gate.should_skip(SAMPLE, "answer = 4", "Done", 4) is False


def test_skip_when_confident():
    high = {"A": 0.0, "B": -50.0, "C": -50.0, "D": -50.0}
    gate = make_gate(high, skip=0.8)
    assert gate.should_skip(SAMPLE, "answer = 4", "Done", 4) is True


def test_skip_when_not_confident():
    low = {"A": -50.0, "B": -50.0, "C": -50.0, "D": 0.0}
    gate = make_gate(low, skip=0.8)
    assert gate.should_skip(SAMPLE, "answer = 4", "Done", 4) is False

# ---- second estimator: yes/no ----
from src.methods.confidence_gate import ConfidenceGate as _Gate, confidence_from_yesno, YESNO_LINE


def test_yesno_confidence_is_p_yes():
    import math
    assert abs(confidence_from_yesno({"A": math.log(0.6), "B": math.log(0.2)}) - 0.75) < 1e-9


def test_yesno_gate_uses_its_own_prompt_and_two_options():
    seen = {}

    class FakeLLM:
        def option_logprobs(self, prompt, options):
            seen["prompt"], seen["options"] = prompt, options
            return {"A": -0.1, "B": -2.5}

    g = _Gate(FakeLLM(), estimator="yesno")
    c = g.confidence({"question": "How many?", "table": None}, "answer = 3", "Done", 3.0)
    assert seen["options"] == ["A", "B"] and seen["prompt"].endswith(YESNO_LINE)
    assert "(A) yes (B) no" in g.few_shot and 0.9 < c < 1 and g.last_logprobs == {"A": -0.1, "B": -2.5}

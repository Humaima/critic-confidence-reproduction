"""Smoke tests for the Phase 2 data + evaluation pipeline.

Runs without a GPU and without any model checkpoints. Covers the loader,
the parser, and the CRITIC stop rule (the one thing standing between
"reproduced the paper" and "reproduced something that looks like it").
"""
from src.data.dataset_loader import load_dataset
from src.evaluation.answer_parser import normalize_answer, finqa_equal
from src.evaluation.metrics import per_iteration_correct


def test_gsm8k_load():
    rows = load_dataset("gsm8k", split="test")
    assert len(rows) == 1319
    assert all(k in rows[0] for k in ("id", "question", "gt", "table", "table_title"))


def test_svamp_load():
    rows = load_dataset("svamp", split="test")
    assert len(rows) == 1000
    assert rows[0]["gt"] is not None


def test_tabmwp_load():
    rows = load_dataset("tabmwp", split="test")
    assert len(rows) == 1000
    # TabMWP rows carry a serialized table
    assert isinstance(rows[0]["table"], str) and rows[0]["table"]


def test_parser_numbers():
    assert normalize_answer("1,200") == 1200.0
    assert normalize_answer("$3.50") == 3.5
    assert normalize_answer("answer = -4.0") == -4.0


def test_finqa_equal_numeric():
    assert finqa_equal(42, 42)
    assert not finqa_equal(42, 43)
    assert finqa_equal(42.0, 42)
    assert not finqa_equal(None, 42)


def test_finqa_equal_percentage():
    # include_percentage=True: 50.0 matches reference 0.5
    assert finqa_equal(50.0, 0.5)
    assert finqa_equal(0.5, 0.5)


def test_stop_rule():
    # From the starter guide: [5, 7, 7, 7, 5] with gold 5
    # First iteration is right, then three 7s in a row fires the stop rule
    # (CRITIC accepts the wrong 7), the last 5 is padded.
    sample = {"pred": [5, 7, 7, 7, 5], "gt": 5}
    assert per_iteration_correct(sample) == [True, False, False, False, False]


def test_oracle_stop_rule():
    # CRITIC*: stop at first correct iteration and pad.
    sample = {"pred": [5, 7, 7, 7, 5], "gt": 5}
    assert per_iteration_correct(sample, oracle=True) == [True, True, True, True, True]

def test_dev_never_overlaps_the_test_pilot():
    # Phase 5 thresholds are tuned on dev, so no dev question may be in the 200-question test pilot
    for name in ("gsm8k", "svamp", "tabmwp"):
        pilot = load_dataset(name, split="test", n=200, seed=0)
        dev = load_dataset(name, split="dev")
        # compare content, not ids: GSM8K ids are row numbers in two different files (train vs test),
        # and TabMWP reuses question templates ("Is the function linear?") with different tables
        same = {(r["question"], r["table"]) for r in pilot} & {(r["question"], r["table"]) for r in dev}
        assert not same, (name, len(same))


def test_svamp_dev_is_200_questions_and_pilot_is_unchanged():
    dev = load_dataset("svamp", split="dev")
    assert len(dev) == 200 and len({r["id"] for r in dev}) == 200
    # the test pilot must stay exactly the same, or the Phase 3-4 results would no longer match
    pilot = load_dataset("svamp", split="test", n=200, seed=0)
    assert [r["id"] for r in pilot][:3] == ["svamp_439", "svamp_621", "svamp_160"]

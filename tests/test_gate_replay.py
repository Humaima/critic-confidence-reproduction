"""Tests for the step 5.4 gate replay (no GPU)."""
from src.evaluation.critic_eval import get_metrics
from src.methods.gate_replay import evaluate_margin, pick_margin, replay_row, sweep


def row(preds, conf, corrected=None, reports=None, gt=5.0, qid="gsm8k_1"):
    n = len(preds)
    return {"id": qid, "gt": gt, "pred": preds, "conf": conf,
            "code": [f"answer = {p}" for p in preds],
            "report": reports or ["Done" if p is not None else "NameError('x')" for p in preds],
            "corrected": corrected if corrected is not None else [True] * (n - 1)}


def test_margin_minus_one_is_plain_critic():
    rows = [row([5.0, 7.0, 7.0, 5.0, 5.0], [0.9, 0.2, 0.2, 0.9, 0.9]),
            row([3.0, None, 5.0, 5.0, 6.0], [0.4, None, 0.6, 0.6, 0.1]),
            row([5.0, 5.0, 8.0, 8.0, 8.0], [0.7, 0.7, 0.3, 0.3, 0.3], corrected=[False, True, True, True])]
    plain = get_metrics(rows)
    replayed = [{"id": r["id"], "gt": r["gt"], "pred": replay_row(r, -1.0)[0]} for r in rows]
    assert get_metrics(replayed) == plain


def test_low_confidence_change_is_rejected():
    r = row([5.0, 7.0, 7.0, 7.0, 7.0], [0.9, 0.3, 0.3, 0.3, 0.3])      # right answer, model proposes 7
    preds, accepted = replay_row(r, 0.0)
    assert preds == [5.0] * 5 and accepted == [False] * 4             # the right answer is kept


def test_confident_fix_is_accepted():
    r = row([3.0, 5.0, 5.0, 5.0, 5.0], [0.2, 0.8, 0.8, 0.8, 0.8])
    preds, _ = replay_row(r, 0.1)
    assert preds == [3.0, 5.0, 5.0, 5.0, 5.0]


def test_crash_rejected_and_crash_fix_accepted():
    crash = row([5.0, None, 5.0, 5.0, 5.0], [0.9, None, 0.9, 0.9, 0.9])
    assert replay_row(crash, 0.0)[0][1] == 5.0                         # crashed revision rejected
    fix = row([None, 4.0, 4.0, 4.0, 4.0], [None, 0.1, 0.1, 0.1, 0.1],
              reports=["NameError('x')"] + ["Done"] * 4)
    assert replay_row(fix, 0.5)[0][1] == 4.0                           # fixing a crash is always kept


def test_margin_is_compared_with_the_kept_program():
    # round 1 rejected (0.5 < 0.6 + 0.2); round 2 must beat the KEPT round-0 program, not round 1
    r = row([5.0, 6.0, 7.0, 7.0, 7.0], [0.6, 0.5, 0.85, 0.85, 0.85])
    preds, accepted = replay_row(r, 0.2)
    assert preds == [5.0, 5.0, 7.0, 7.0, 7.0] and accepted == [False, True]


def test_sweep_and_pick():
    rows = [row([5.0, 7.0, 7.0, 7.0, 7.0], [0.9, 0.3, 0.3, 0.3, 0.3]),
            row([3.0, 5.0, 5.0, 5.0, 5.0], [0.2, 0.8, 0.8, 0.8, 0.8])]
    table = sweep(rows, (-1.0, 0.0, 0.7))
    assert [t["accuracy"] for t in table] == [50.0, 100.0, 50.0]
    assert pick_margin(table) == 0.0
    assert evaluate_margin(rows, 0.0)["broken (r->w)"] == 0


def test_replay_equals_the_real_gated_loop_when_proposals_do_not_depend_on_the_kept_program():
    """Run the real critic_batch with a gate, and plain CRITIC + replay, on the same scripted model."""
    from src.methods.confidence_gate import ConfidenceGate
    from src.methods.critic import critic_batch
    from tests.test_critic import PROMPT, ScriptedLLM, pot

    # each round proposes a different program (comment makes the code differ), answers from the script
    scripts = {"apples": ["answer = 7 # r1", "answer = 12 # r2", "answer = 9 # r3", "answer = 12 # r4"],
               "pears":  ["answer = 3 # r1", "answer = x # r2", "answer = 4 # r3", "answer = 4 # r4"]}
    conf_of = {7.0: 0.30, 12.0: 0.80, 9.0: 0.50, 3.0: 0.70, 4.0: 0.75, 5.0: 0.60, 2.0: 0.65}

    class FakeConfGate(ConfidenceGate):
        def __init__(self, margin):
            super().__init__(llm=None, accept_margin=margin, few_shot="")
        def confidence(self, sample, code, report, pred):
            return conf_of[pred]

    def start():
        return [pot("gsm8k_1", "apples", "answer = 5", 5.0, 12.0), pot("gsm8k_2", "pears", "answer = 2", 2.0, 4.0)]

    plain = critic_batch(ScriptedLLM(scripts), PROMPT, start())
    for r in plain:
        r["conf"] = [None if (p is None or rep != "Done") else conf_of[p] for p, rep in zip(r["pred"], r["report"])]
    for margin in (-1.0, 0.0, 0.1, 0.25):
        gated = critic_batch(ScriptedLLM(scripts), PROMPT, start(), gate=FakeConfGate(margin))
        for g, p in zip(gated, plain):
            preds, accepted = replay_row(p, margin)
            assert preds == g["pred"], (margin, preds, g["pred"])
            assert accepted == g["accepted"], (margin, accepted, g["accepted"])


def test_score_confidence_scores_each_program_once_and_resumes(tmp_path):
    import json
    from scripts.score_confidence import score_rows

    class CountingGate:
        calls = 0
        def confidence(self, sample, code, report, pred):
            CountingGate.calls += 1
            return 0.5
    rows = [row([5.0, 7.0, None, 7.0, 7.0], None, qid="gsm8k_1"), row([1.0, 1.0, 1.0, 1.0, 1.0], None, qid="gsm8k_2")]
    rows[0]["code"][3] = rows[0]["code"][1]                  # round 3 repeats round 1's program
    rows[1]["code"] = ["answer = 1"] * 5                      # one program, scored once
    out = tmp_path / "x_conf.jsonl"
    score_rows(CountingGate(), rows[:1], str(out))
    score_rows(CountingGate(), rows, str(out))                # resumes: only gsm8k_2 is new
    got = [json.loads(l) for l in open(out)]
    assert [g["id"] for g in got] == ["gsm8k_1", "gsm8k_2"]
    assert got[0]["conf"] == [0.5, 0.5, None, 0.5, 0.5]       # crash -> None
    assert CountingGate.calls == 2 + 1                         # q1: 5.0 and 7.0 (rounds 3-4 repeat round 1); q2: once


# ---- Phase 5 improvements: crash-fix-only baseline, AUROC, shared margin ----
from src.methods.gate_replay import CRASH_ONLY, conf_auroc, pick_shared_margin


def test_crash_only_margin_keeps_only_crash_fixes():
    good_fix = row([3.0, 5.0, 5.0, 5.0, 5.0], [0.1, 0.99, 0.99, 0.99, 0.99])     # very confident fix
    crash_fix = row([None, 5.0, 5.0, 5.0, 5.0], [None, 0.2, 0.2, 0.2, 0.2],
                    reports=["NameError('x')"] + ["Done"] * 4)
    assert replay_row(good_fix, CRASH_ONLY)[0][-1] == 3.0                        # blocked
    assert replay_row(crash_fix, CRASH_ONLY)[0][-1] == 5.0                       # kept


def test_conf_auroc():
    perfect = [row([5.0, 3.0], [0.9, 0.1]), row([2.0, 5.0], [0.2, 0.8])]
    assert conf_auroc(perfect, "gsm8k") == 1.0
    flat = [row([5.0, 3.0], [0.5, 0.5])]
    assert conf_auroc(flat, "gsm8k") == 0.5


def test_shared_margin_uses_the_mean_over_datasets():
    a = [{"margin": 0.0, "accuracy": 50.0, "regression %": 5.0}, {"margin": 0.1, "accuracy": 48.0, "regression %": 0.0}]
    b = [{"margin": 0.0, "accuracy": 30.0, "regression %": 9.0}, {"margin": 0.1, "accuracy": 36.0, "regression %": 0.0}]
    assert pick_shared_margin({"x": a, "y": b}) == 0.1                           # mean 42 beats mean 40

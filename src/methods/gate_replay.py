"""Step 5.4: choose the gate margin on dev questions without re-running CRITIC for every margin.

Running gated CRITIC once per margin costs a full CRITIC run each time (hours on a T4).
Instead we run plain CRITIC on the dev questions once, score the confidence of every program
in it (scripts/score_confidence.py), and then *replay* the gate on that record for any margin.
This takes seconds on a CPU.

The replay applies exactly the rules of ConfidenceGate.decide and critic_batch:
  - the model wrote the same code again  -> nothing to decide, the answer stays
  - the new program crashed / no answer  -> reject (keep the previous program)
  - the previous program had crashed     -> accept (the new one fixes the crash)
  - same answer as the previous program  -> accept (no-op)
  - otherwise accept only if conf(new) - conf(kept) >= margin
A rejected change repeats the kept answer, so the CRITIC stop rule then works as usual.

One approximation: in a real gated run, after a rejection the next critique is written about the
kept program; in the replay, the next proposal comes from the recorded (ungated) run. So the replay
is used only to CHOOSE the margin on dev. The reported result is a real gated run on the test
questions with that margin (step 5.5).

margin = -1 accepts every non-crashing change, which gives exactly the plain CRITIC scores
(tested), so the sweep always includes plain CRITIC as its first row.
"""
from src.evaluation.critic_eval import get_metrics, score_sample

CRASH_ONLY = 99.0   # a margin no change can reach: only crash fixes are kept (baseline with no confidence)
DEFAULT_MARGINS = (-1.0, 0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, CRASH_ONLY)


def _ok(pred, report):
    return pred is not None and report == "Done"


def replay_row(row, margin):
    """Answers per round (round 0 = PoT) if the gate with this margin had been used.
    row needs pred, report, code (5 each), corrected (4) and conf (5; None where not scored)."""
    conf = row["conf"]
    k = 0                                     # index of the kept program
    preds, accepted = [row["pred"][0]], []
    for i in range(1, len(row["pred"])):
        if not row["corrected"][i - 1]:       # same code again: no gate call, answer stays
            preds.append(row["pred"][k])
            continue
        p_new, r_new = row["pred"][i], row["report"][i]
        p_old, r_old = row["pred"][k], row["report"][k]
        if not _ok(p_new, r_new):
            accept, counted = False, True     # rule 1: revision crashed
        elif not _ok(p_old, r_old):
            accept, counted = True, True      # rule 2: revision fixes a crash
        elif p_new == p_old:
            accept, counted = True, False     # rule 3: same answer
        else:
            c_new, c_old = conf[i], conf[k]
            if c_new is None or c_old is None:
                raise ValueError(f"{row['id']}: missing confidence for round {i} or {k}")
            accept, counted = (c_new - c_old) >= margin, True   # rule 4
        if counted:
            accepted.append(accept)
        if accept:
            k = i
        preds.append(row["pred"][k])
    return preds, accepted


def evaluate_margin(rows, margin):
    """Scores of the replayed gate: same metrics as the Phase 4 tables."""
    replayed, acc_flags = [], []
    for r in rows:
        preds, accepted = replay_row(r, margin)
        replayed.append({"id": r["id"], "gt": r["gt"], "pred": preds})
        acc_flags += accepted
    by_round = get_metrics(replayed)
    corr = [score_sample(r) for r in replayed]
    rr = sum(c[0] and c[-1] for c in corr); rw = sum(c[0] and not c[-1] for c in corr)
    wr = sum(not c[0] and c[-1] for c in corr); ww = len(corr) - rr - rw - wr
    return {
        "margin": margin,
        "accuracy": by_round[-1],
        "start (PoT)": by_round[0],
        "fixed (w->r)": wr,
        "broken (r->w)": rw,
        "correction success %": round(100 * wr / max(wr + ww, 1), 1),
        "regression %": round(100 * rw / max(rr + rw, 1), 1),
        "changes accepted %": round(100 * sum(acc_flags) / max(len(acc_flags), 1), 1),
        "gate decisions": len(acc_flags),
    }


def sweep(rows, margins=DEFAULT_MARGINS):
    return [evaluate_margin(rows, m) for m in margins]


def conf_auroc(rows, dataset):
    """How well the confidence ranks right programs above wrong ones (0.5 = guessing, 1 = perfect).
    Uses every scored program in every round; ties count half."""
    from src.evaluation.answer_parser import answers_match
    right, wrong = [], []
    for r in rows:
        for p, c in zip(r["pred"], r["conf"]):
            if c is not None:
                (right if answers_match(p, r["gt"], dataset) else wrong).append(c)
    if not right or not wrong:
        return float("nan")
    wrong.sort()
    import bisect
    wins = sum(bisect.bisect_left(wrong, c) + 0.5 * (bisect.bisect_right(wrong, c) - bisect.bisect_left(wrong, c))
               for c in right)
    return round(wins / (len(right) * len(wrong)), 3)


def pick_shared_margin(tables):
    """One margin for all datasets: highest mean dev accuracy; ties -> lower mean regression,
    then the smaller margin. tables = {dataset: sweep(...)} over the same margins."""
    margins = [t["margin"] for t in next(iter(tables.values()))]
    def score(i):
        acc = sum(tab[i]["accuracy"] for tab in tables.values()) / len(tables)
        reg = sum(tab[i]["regression %"] for tab in tables.values()) / len(tables)
        return (round(acc, 4), -reg, -margins[i])
    return margins[max(range(len(margins)), key=score)]


def pick_margin(table):
    """Highest dev accuracy; ties -> lower regression; still tied -> smaller margin.
    margin -1 (plain CRITIC) is allowed to win: then the gate does not help on dev."""
    best = max(table, key=lambda t: (t["accuracy"], -t["regression %"], -t["margin"]))
    return best["margin"]

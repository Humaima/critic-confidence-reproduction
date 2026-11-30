"""Summarise Phase 4 CRITIC results (Member 1).

Usage (repo root):
    python -m scripts.summarize_critic results/gsm8k_test_n200_critic.jsonl [more files ...]

Per file it prints:
  - accuracy after each round (round 0 = the PoT answer), CRITIC and CRITIC* (oracle)
  - the four transitions initial -> final, correction success rate, regression rate
  - cost: tool calls, tokens, seconds per question, rounds actually run
Scoring uses metrics.per_iteration_correct, i.e. the official stop rule and answers_match.
"""
import json
import sys

from src.evaluation.metrics import per_iteration_correct


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def summarize(rows):
    n = len(rows)
    critic = [per_iteration_correct(r) for r in rows]
    oracle = [per_iteration_correct(r, oracle=True) for r in rows]
    rounds = len(critic[0])
    acc = [round(100 * sum(c[i] for c in critic) / n, 1) for i in range(rounds)]
    acc_oracle = [round(100 * sum(c[i] for c in oracle) / n, 1) for i in range(rounds)]

    rr = sum(c[0] and c[-1] for c in critic)
    rw = sum(c[0] and not c[-1] for c in critic)
    wr = sum(not c[0] and c[-1] for c in critic)
    ww = n - rr - rw - wr
    ran = [len(r.get("corrected", [])) for r in rows]          # rounds actually generated
    changed = sum(sum(r.get("corrected", [])) for r in rows)
    return {
        "n": n,
        "accuracy_by_round": acc,
        "oracle_by_round": acc_oracle,
        "initial_accuracy": acc[0],
        "final_accuracy": acc[-1],
        "right_to_right": rr, "right_to_wrong": rw, "wrong_to_right": wr, "wrong_to_wrong": ww,
        "correction_success_rate": round(100 * wr / max(wr + ww, 1), 1),   # of initially wrong, % fixed
        "regression_rate": round(100 * rw / max(rr + rw, 1), 1),           # of initially right, % broken
        "avg_rounds_run": round(sum(ran) / n, 2),
        "code_changed_%_of_rounds": round(100 * changed / max(sum(ran), 1), 1),
        "avg_tool_calls": round(sum(r.get("tool_calls", 0) for r in rows) / n, 2),
        "avg_tokens": round(sum(r.get("tokens", 0) for r in rows) / n),
        "sec_per_question": round(sum(r.get("latency_s", 0) for r in rows) / n, 1),
    }


def print_summary(path):
    s = summarize(load(path))
    print("=" * 70)
    print(path, f"({s['n']} questions)")
    print("  accuracy by round   (CRITIC) :", s["accuracy_by_round"])
    print("  accuracy by round   (CRITIC*):", s["oracle_by_round"])
    print(f"  PoT {s['initial_accuracy']}%  ->  CRITIC {s['final_accuracy']}%")
    print(f"  right->right {s['right_to_right']} | right->wrong {s['right_to_wrong']} | "
          f"wrong->right {s['wrong_to_right']} | wrong->wrong {s['wrong_to_wrong']}")
    print(f"  correction success {s['correction_success_rate']}% | regression {s['regression_rate']}%")
    print(f"  rounds run {s['avg_rounds_run']} | code changed in {s['code_changed_%_of_rounds']}% of rounds | "
          f"tool calls {s['avg_tool_calls']} | tokens {s['avg_tokens']} | {s['sec_per_question']} s/question")
    return s


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for p in sys.argv[1:]:
        print_summary(p)

"""Metrics for the CRITIC reproduction.

Ports the stop rule from the original CRITIC evaluate.py and adds the
project's metrics: per-iteration correctness, correction success rate,
regression rate, acceptance rate.

Usage:
    python -m src.evaluation.metrics results/raw/<file>.jsonl

Each line of the JSONL is expected to be:
    {"pred": <list or scalar>, "gt": <gold>, ...optional metadata...}
where pred is the sequence of predictions across iterations.
"""
import json
import sys

from src.evaluation.answer_parser import answers_match, normalize_answer


def per_iteration_correct(sample, oracle=False):
    """Return a list of booleans: whether each iteration's answer is correct.

    - None predictions (crashed tool calls) reuse the previous prediction.
    - CRITIC stop rule: stop once the same answer appears 3 iterations in a row.
    - CRITIC* (oracle=True): stop at the first correct iteration.
    After the stop point, subsequent iterations are padded with the stop value
    so that only the pre-stop behaviour counts.
    """
    preds_raw = (
        sample["pred"]
        if isinstance(sample["pred"], list)
        else [normalize_answer(sample["pred"])]
    )
    preds = []
    for p in preds_raw:
        preds.append(preds[-1] if (p is None and preds) else p)
    dataset = str(sample.get("id", "")).split("_")[0]           # ids look like "tabmwp_17"
    correct = [answers_match(p, sample["gt"], dataset) for p in preds]
    if oracle:
        stop = next((i for i, c in enumerate(correct) if c), None)
    else:
        stop = next(
            (i for i in range(2, len(preds)) if preds[i] == preds[i - 1] == preds[i - 2]),
            None,
        )
    if stop is not None:
        correct[stop + 1:] = [correct[stop]] * (len(correct) - stop - 1)
    return correct


def correction_analysis(samples):
    """Aggregate right->right, right->wrong, wrong->right, wrong->wrong transitions."""
    stats = {
        "n": 0,
        "rr": 0, "rw": 0, "wr": 0, "ww": 0,
        "correction_success_rate": 0.0,
        "regression_rate": 0.0,
        "acceptance_rate": 0.0,
        "avg_tool_calls": 0.0,
        "avg_tokens": 0.0,
        "avg_latency": 0.0,
    }
    tool_calls, tokens, latencies = [], [], []
    for s in samples:
        c = per_iteration_correct(s)
        if not c:
            continue
        stats["n"] += 1
        init, final = c[0], c[-1]
        if init and final:
            stats["rr"] += 1
        elif init and not final:
            stats["rw"] += 1
        elif not init and final:
            stats["wr"] += 1
        else:
            stats["ww"] += 1
        if "tool_calls" in s:
            tool_calls.append(s["tool_calls"])
        if "tokens" in s:
            tokens.append(s["tokens"])
        if "latency" in s:
            latencies.append(s["latency"])

    init_right = stats["rr"] + stats["rw"]
    init_wrong = stats["wr"] + stats["ww"]
    if init_right:
        stats["regression_rate"] = stats["rw"] / init_right * 100
    if init_wrong:
        stats["correction_success_rate"] = stats["wr"] / init_wrong * 100
    if stats["n"]:
        stats["acceptance_rate"] = (stats["rr"] + stats["wr"]) / stats["n"] * 100
    if tool_calls:
        stats["avg_tool_calls"] = sum(tool_calls) / len(tool_calls)
    if tokens:
        stats["avg_tokens"] = sum(tokens) / len(tokens)
    if latencies:
        stats["avg_latency"] = sum(latencies) / len(latencies)
    return stats


def _load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python -m src.evaluation.metrics <results.jsonl>")
        sys.exit(1)
    samples = _load(sys.argv[1])
    print(json.dumps(correction_analysis(samples), indent=2))
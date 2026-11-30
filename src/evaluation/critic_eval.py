"""CRITIC and CRITIC* (oracle) evaluation, ported line by line from the official repo:
microsoft/ProphetNet/CRITIC/src/program/evaluate.py, function get_metrics(file_path, oracle).

For every question, the list of answers [round 0 (PoT), round 1, ..., round 4] is scored:
  1. a None answer (crashed program) reuses the previous answer
  2. each answer is marked right or wrong against the gold answer
  3. CRITIC        : stop at the first round where the answer is the same 3 times in a row
                     ("stop if no correction twice"); later rounds keep the score of that round
     CRITIC*/oracle: stop at the first round with a correct answer ("only revise incorrect
                     answers"); it uses the gold answer, so it is an upper limit, not a method
  4. the result is the % correct after each round; the last number is the reported accuracy.
Only change from the repo: TabMWP answers are compared with answers_match (fractions as
numbers, text case-insensitive). GSM8K and SVAMP use finqa_equal exactly as in the repo.

Usage (repo root), same printout as the repo:
    python -m src.evaluation.critic_eval results/gsm8k_test_n200_critic_r4.jsonl
"""
import json
import sys

import numpy as np

from src.evaluation.answer_parser import answers_match, normalize_answer


def score_sample(sample, oracle=False, dataset=None):
    """Right/wrong per round for one question, with the repo's stop rule applied."""
    dataset = dataset or str(sample.get("id", "")).split("_")[0]
    preds = []

    # for inference result evaluation
    pred = sample["pred"]
    if not isinstance(pred, list):
        pred = [normalize_answer(pred)]

    # if None use previous answer
    for p in pred:
        preds.append(preds[-1] if (p is None and preds) else p)

    is_correct = [answers_match(p, sample["gt"], dataset) for p in preds]

    if oracle:  # critic(oracle): only revise incorrect answer
        stop_idx = next((i for i, c in enumerate(is_correct) if c), None)
    else:       # critic: stop if no correction twice (double check)
        stop_idx = next((i for i in range(2, len(preds)) if preds[i] == preds[i - 1] == preds[i - 2]), None)

    if stop_idx is not None:
        is_correct[stop_idx + 1:] = [is_correct[stop_idx]] * (len(is_correct) - stop_idx - 1)
    return is_correct


def get_metrics(rows, oracle=False):
    """% correct after each round (round 0 = PoT), as in the repo's get_metrics."""
    scores = [score_sample(s, oracle) for s in rows]
    col_means = np.array(scores).mean(axis=0)
    return [float(x) for x in np.round(col_means * 100, decimals=1)]


def load(path):
    with open(path, encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def evaluate_file(path):
    """Print CRITIC and CRITIC (oracle) for one results file, like the repo's __main__."""
    rows = load(path)
    print(path)
    print("num of samples:", len(rows))
    critic, oracle = get_metrics(rows, oracle=False), get_metrics(rows, oracle=True)
    print("CRITIC:         ", critic)
    print("CRITIC (oracle):", oracle)
    return {"n": len(rows), "critic": critic, "oracle": oracle}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for p in sys.argv[1:]:
        evaluate_file(p)
        print()

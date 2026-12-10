"""Check for test questions that also appear inside the few-shot prompts.

The starter guide reports that a small number of test questions are present
in the few-shot prompts (9 GSM8K, 3 SVAMP, 3 TabMWP test1k) as a text match.
Keeping those questions makes our reproduction comparable to the paper; this
script quantifies the overlap so we can also report accuracy with them removed.

Method: exact substring on lower-cased, punctuation-stripped, whitespace-collapsed
text. TabMWP questions have an appended "Please select from the following
options: [...]" suffix from the loader which is stripped before matching.

Usage:
    python -m scripts.check_prompt_overlap
"""
import re
from pathlib import Path

from src.data.dataset_loader import load_dataset

PROMPT_ROOT = Path("prompts")
DATASETS = ("gsm8k", "svamp", "tabmwp")

_TABMWP_SUFFIX = re.compile(
    r"\s*(?:Please select from the following options:|Choose from the the options:).*$",
    re.S,
)


def _normalise(text: str) -> str:
    """Lower-case, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _strip_loader_suffix(question: str, dataset: str) -> str:
    if dataset == "tabmwp":
        return _TABMWP_SUFFIX.sub("", question)
    return question


def _load_prompt_text(dataset: str) -> str:
    parts = []
    for path in sorted((PROMPT_ROOT / dataset).glob("*.md")):
        parts.append(path.read_text(encoding="utf-8"))
    return _normalise("\n".join(parts))


def find_overlaps(dataset: str):
    prompt_text = _load_prompt_text(dataset)
    rows = load_dataset(dataset, split="test")
    hits = []
    for r in rows:
        q = _strip_loader_suffix(r["question"], dataset)
        q_norm = _normalise(q)
        if q_norm and q_norm in prompt_text:
            hits.append(r)
    return hits, rows


def main():
    grand_total = 0
    for ds in DATASETS:
        hits, rows = find_overlaps(ds)
        grand_total += len(hits)
        print(f"\n=== {ds} ===")
        print(f"test rows: {len(rows)}, overlap with prompts: {len(hits)}")
        for r in hits:
            print(f"  {r['id']}: {r['question'][:120]}")
    print(f"\nTotal overlapping questions: {grand_total}")
    print("Guide expectation: 9 (GSM8K) + 3 (SVAMP) + 3 (TabMWP) = 15")
    print("Our method (exact substring, suffix-stripped): see note in results/tables/README.md")


if __name__ == "__main__":
    main()

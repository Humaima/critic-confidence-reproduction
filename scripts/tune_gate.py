"""Step 5.4 (CPU part): pick the gate margin on dev by replaying the gate (see src/methods/gate_replay.py).

Usage (repo root), one or more *_conf.jsonl files from scripts/score_confidence.py:
    python -m scripts.tune_gate results/gsm8k_dev_n200_critic_r4k_conf.jsonl results/svamp_dev_n200_critic_r4k_conf.jsonl ...
Prints Table D for every file and writes the chosen margins to results/tables/gate_margins.json
(or --out). Use dev files only: choosing the margin on test questions would make the result unfair.
"""
import argparse
import json
import os

from src.methods.gate_replay import DEFAULT_MARGINS, pick_margin, sweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--margins", default=",".join(str(m) for m in DEFAULT_MARGINS))
    ap.add_argument("--out", default="results/tables/gate_margins.json")
    a = ap.parse_args()
    margins = [float(m) for m in a.margins.split(",")]
    chosen = {}
    for path in a.files:
        name = os.path.basename(path)
        if "_test_" in name:
            print(f"WARNING: {name} is a test file. Pick the margin on dev files only.")
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        table = sweep(rows, margins)
        best = pick_margin(table)
        chosen[name.split("_")[0]] = {"margin": best, "file": name, "table": table}
        print("=" * 100)
        print(f"{name} ({len(rows)} questions). Margin -1 = plain CRITIC (every change kept).")
        cols = list(table[0])
        print(" | ".join(f"{c:>12}" for c in cols))
        for t in table:
            mark = "  <- chosen" if t["margin"] == best else ""
            print(" | ".join(f"{t[c]:>12}" for c in cols) + mark)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=1)
    print("\nchosen margins:", {k: v["margin"] for k, v in chosen.items()}, "->", a.out)


if __name__ == "__main__":
    main()

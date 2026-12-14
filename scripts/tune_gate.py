"""Step 5.4 (CPU part): pick the gate margin on dev by replaying the gate (see src/methods/gate_replay.py).

Usage (repo root), one or more *_conf*.jsonl files from scripts/score_confidence.py:
    python -m scripts.tune_gate results/gsm8k_dev_n200_critic_r4k_conf.jsonl results/svamp_dev_n200_critic_r4k_conf.jsonl ...
Files of the same estimator (_conf.jsonl = options, _conf_yesno.jsonl = yesno) are grouped together.
For each file it prints Table D and the confidence AUROC. For each estimator it prints ONE shared margin
(best mean dev accuracy over the datasets); this shared margin is the one to use on test.
The margin 99 row is the "crash-fix only" baseline: no change is kept unless it fixes a crashed program.
Writes everything to results/tables/gate_margins.json (or --out). Use dev files only.
"""
import argparse
import json
import os
import re

from src.methods.gate_replay import (CRASH_ONLY, DEFAULT_MARGINS, conf_auroc, pick_margin,
                                     pick_shared_margin, sweep)


def estimator_of(name):
    m = re.search(r"_conf(?:_([a-z0-9]+))?\.jsonl$", name)
    return (m.group(1) if m and m.group(1) else "options")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--margins", default=",".join(str(m) for m in DEFAULT_MARGINS))
    ap.add_argument("--out", default="results/tables/gate_margins.json")
    a = ap.parse_args()
    margins = [float(m) for m in a.margins.split(",")]
    out = {}
    for path in a.files:
        name = os.path.basename(path)
        if "_test_" in name:
            print(f"WARNING: {name} is a test file. Pick the margin on dev files only.")
        ds, est = name.split("_")[0], estimator_of(name)
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        table = sweep(rows, margins)
        auroc = conf_auroc(rows, ds)
        best = pick_margin(table)
        out.setdefault(est, {"datasets": {}})["datasets"][ds] = {
            "file": name, "auroc": auroc, "best_margin": best, "table": table}
        print("=" * 100)
        print(f"{name} ({len(rows)} questions, estimator {est}). Confidence AUROC {auroc} (0.5 = guessing).")
        print(f"Margin -1 = plain CRITIC (every change kept). Margin {CRASH_ONLY:g} = crash-fix only (no confidence).")
        cols = list(table[0])
        print(" | ".join(f"{c:>12}" for c in cols))
        for t in table:
            mark = "  <- best for this dataset" if t["margin"] == best else ""
            print(" | ".join(f"{t[c]:>12}" for c in cols) + mark)
    print("=" * 100)
    for est, v in out.items():
        tables = {ds: d["table"] for ds, d in v["datasets"].items()}
        v["shared_margin"] = pick_shared_margin(tables)
        i = margins.index(v["shared_margin"])
        accs = {ds: t[i]["accuracy"] for ds, t in tables.items()}
        mean_auroc = sum(d["auroc"] for d in v["datasets"].values()) / len(tables)
        v["mean_auroc"] = round(mean_auroc, 3)
        v["mean_accuracy_at_shared_margin"] = round(sum(accs.values()) / len(accs), 2)
        print(f"estimator {est:8}: shared margin {v['shared_margin']:g} -> dev accuracy {accs} "
              f"(mean {v['mean_accuracy_at_shared_margin']}), mean AUROC {v['mean_auroc']}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()

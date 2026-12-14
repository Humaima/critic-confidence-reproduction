"""Phase 5 report figures (PNG, 300 dpi) and example cases, from the files in results/.

Usage (repo root):
    python -m scripts.make_phase5_figures --e4 results/test --out results/figures

Needs: results/test/<ds>_test_n200_critic_r4k.jsonl (E4, Phase 4) and
       results/test/<ds>_test_n200_critic_gate_m0.1_r4k.jsonl (E5), results/dev/*_conf.jsonl and
       results/tables/gate_margins.json.

Figure 4  Fixed vs broken answers, E4 (plain CRITIC) vs E5 (with the gate), per dataset
Figure 5  Dev margin sweep: accuracy and regression for each margin, per dataset (how 0.1 was chosen)
Figure 6  Confidence of right vs wrong programs on dev (why the gate is conservative)
It also prints a strict-scoring check: the official finqa_equal also accepts gold/100 and gold*100 with
rounding, so for example an answer of 0 counts as right when the gold answer is 4. The check scores E4 and E5
again with exact matching, to show that the conclusions do not depend on this.
It also writes results/tables/phase5_examples.md: a few questions the gate saved and a few good
fixes it blocked, with the confidence values, for the error-analysis part of the report.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.answer_parser import _to_number, answers_match
from src.evaluation.critic_eval import score_sample

E4C, E5C, BAD = "#257de0", "#00b894", "#e0464e"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"gsm8k": "GSM8K", "svamp": "SVAMP", "tabmwp": "TabMWP"}
DS = list(NAMES)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fixed_broken(rows):
    c = [score_sample(r) for r in rows]
    return sum(not x[0] and x[-1] for x in c), sum(x[0] and not x[-1] for x in c)


def fig4(test_dir, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=False)
    for ax, ds in zip(axes, DS):
        e4 = load(f"{test_dir}/{ds}_test_n200_critic_r4k.jsonl")
        e5 = load(f"{test_dir}/{ds}_test_n200_critic_gate_m0.1_r4k.jsonl")
        (f4, b4), (f5, b5) = fixed_broken(e4), fixed_broken(e5)
        x = [0, 1]
        ax.bar([i - 0.18 for i in x], [f4, b4], 0.36, color=E4C, label="E4 CRITIC")
        ax.bar([i + 0.18 for i in x], [f5, b5], 0.36, color=E5C, label="E5 CRITIC + gate")
        for i, (a, b) in enumerate(((f4, f5), (b4, b5))):
            ax.text(i - 0.18, a, str(a), ha="center", va="bottom", fontsize=9, color=INK)
            ax.text(i + 0.18, b, str(b), ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(x, ["fixed\n(wrong -> right)", "broken\n(right -> wrong)"])
        ax.set_title(NAMES[ds], color=INK)
        style(ax)
    axes[0].set_ylabel("questions (of 200)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("The gate removes broken answers, but also blocks some fixes", color=INK)
    fig.tight_layout()
    fig.savefig(f"{out}/fig4_fixed_vs_broken.png", dpi=300)
    plt.close(fig)


def fig5(margins_json, out):
    d = json.load(open(margins_json))["options"]["datasets"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ds, color in zip(DS, (E4C, E5C, "#f47230")):
        rows = [t for t in d[ds]["table"] if t["margin"] < 50]      # drop the 99 baseline row
        m = [t["margin"] for t in rows]
        x = range(len(m))                                            # evenly spaced, so -1 does not squash the rest
        axes[0].plot(x, [t["accuracy"] for t in rows], "o-", color=color, label=NAMES[ds])
        axes[1].plot(x, [t["regression %"] for t in rows], "o-", color=color, label=NAMES[ds])
    labels = ["plain\nCRITIC" if v == -1 else f"{v:g}" for v in m]
    for ax, title in zip(axes, ("Dev accuracy (%)", "Dev regression (% of right answers broken)")):
        i = m.index(0.1)
        ax.axvline(i, color=MUTED, ls="--", lw=1)
        ax.text(i, ax.get_ylim()[1], " chosen 0.1", color=MUTED, va="top", fontsize=8)
        ax.set_xticks(list(x), labels, fontsize=8)
        ax.set_xlabel("margin")
        ax.set_title(title, color=INK, fontsize=10)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/fig5_dev_margin_sweep.png", dpi=300)
    plt.close(fig)


def fig6(dev_dir, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, ds in zip(axes, DS):
        right, wrong = [], []
        for r in load(f"{dev_dir}/{ds}_dev_n200_critic_r4k_conf.jsonl"):
            for p, c in zip(r["pred"], r["conf"]):
                if c is not None:
                    (right if answers_match(p, r["gt"], ds) else wrong).append(c)
        bins = [i / 40 for i in range(41)]
        ax.hist(wrong, bins=bins, density=True, alpha=0.6, color=BAD, label=f"wrong (n={len(wrong)})")
        ax.hist(right, bins=bins, density=True, alpha=0.6, color=E5C, label=f"right (n={len(right)})")
        ax.set_xlim(0.3, 0.95)
        ax.set_title(NAMES[ds], color=INK)
        ax.set_xlabel("confidence")
        ax.legend(frameon=False, fontsize=7)
        style(ax)
    axes[0].set_ylabel("density")
    fig.suptitle("Right and wrong programs get almost the same confidence (dev)", color=INK)
    fig.tight_layout()
    fig.savefig(f"{out}/fig6_confidence_right_vs_wrong.png", dpi=300)
    plt.close(fig)


def examples(test_dir, out_md, k=3):
    lines = ["# Phase 5 example cases (test questions)", "",
             "Made by `scripts/make_phase5_figures.py`. conf = the gate's confidence (0-1).", ""]
    for ds in DS:
        e4 = {r["id"]: r for r in load(f"{test_dir}/{ds}_test_n200_critic_r4k.jsonl")}
        e5 = load(f"{test_dir}/{ds}_test_n200_critic_gate_m0.1_r4k.jsonl")
        saved, blocked = [], []
        for r in e5:
            s5, s4 = score_sample(r), score_sample(e4[r["id"]])
            if s5[0] and s5[-1] and not s4[-1]:
                saved.append(r)            # E4 broke it, E5 kept it right
            for g in r["gate_log"]:
                if g["rule"] == "margin" and not g["accepted"] and answers_match(g["proposed_pred"], r["gt"], ds) \
                        and not s5[-1]:
                    blocked.append((r, g))  # a right answer the gate refused, question ended wrong
                    break
        lines += [f"## {NAMES[ds]}", "",
                  f"Saved by the gate (CRITIC broke it, the gate kept it right): {len(saved)} questions. "
                  f"Good fixes blocked (right answer proposed, refused, question ended wrong): {len(blocked)}.", ""]
        for r in saved[:k]:
            lines += [f"- **Saved** `{r['id']}`: gold {r['gt']}; CRITIC's answers by round {e4[r['id']]['pred']}; "
                      f"with the gate {r['pred']}.", f"  Question: {r['question'][:200]}"]
        for r, g in blocked[:k]:
            lines += [f"- **Blocked fix** `{r['id']}`: gold {r['gt']}; proposed {g['proposed_pred']} in round {g['iter']} "
                      f"with conf {g['conf_new']:.3f} vs kept {g['conf_old']:.3f} (needed +0.1); "
                      f"final answers {r['pred']}.", f"  Question: {r['question'][:200]}"]
        lines.append("")
    open(out_md, "w", encoding="utf-8").write("\n".join(lines))


def strict_match(pred, gt):
    if pred is None:
        return False
    p, g = _to_number(pred), _to_number(gt)
    if p is not None and g is not None:
        return abs(p - g) <= 1e-4 * max(1.0, abs(g))
    return str(pred).strip().lower() == str(gt).strip().lower()


def strict_check(test_dir):
    """Accuracy and broken answers with exact matching, same stop rule as critic_eval."""
    print("Strict-scoring check (exact match instead of finqa_equal):")
    print(f"{'dataset':8} {'method':8} {'PoT':>6} {'final':>6} {'final (official)':>17} {'broken':>7}")
    for ds in DS:
        for name, tag in (("E4", "critic_r4k"), ("E5", "critic_gate_m0.1_r4k")):
            rows = load(f"{test_dir}/{ds}_test_n200_{tag}.jsonl")
            pot = fin = broken = official = 0
            for r in rows:
                preds = []
                for p in r["pred"]:
                    preds.append(preds[-1] if p is None and preds else p)
                stop = next((i for i in range(2, len(preds)) if preds[i] == preds[i - 1] == preds[i - 2]), len(preds) - 1)
                a, b = strict_match(preds[0], r["gt"]), strict_match(preds[stop], r["gt"])
                pot += a; fin += b; broken += a and not b; official += score_sample(r)[-1]
            n = len(rows)
            print(f"{NAMES[ds]:8} {name:8} {100*pot/n:6.1f} {100*fin/n:6.1f} {100*official/n:17.1f} {broken:7d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e4", default="results/test", help="folder with E4 and E5 test files")
    ap.add_argument("--dev", default="results/dev")
    ap.add_argument("--margins", default="results/tables/gate_margins.json")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig4(a.e4, a.out)
    fig5(a.margins, a.out)
    fig6(a.dev, a.out)
    examples(a.e4, "results/tables/phase5_examples.md")
    strict_check(a.e4)
    print("saved fig4_fixed_vs_broken.png, fig5_dev_margin_sweep.png, fig6_confidence_right_vs_wrong.png in", a.out,
          "and results/tables/phase5_examples.md")


if __name__ == "__main__":
    main()

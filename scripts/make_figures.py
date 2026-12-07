"""Make the report figures (PNG, 300 dpi) from the results files.

Usage (repo root):
    python -m scripts.make_figures --results "G:/My Drive/critic_results" --out results/figures

Figure 1  Phase 3 baselines: Vanilla and PoT, ours vs paper, all three datasets
Figure 2  Accuracy after each CRITIC round (CRITIC and CRITIC*), E4 and E3, one panel per dataset,
          with the paper's PoT start and CRITIC / CRITIC* end points
Figure 3  GSM8K: effect of which few-shot examples are kept (run _r4 vs _r4k)
Re-run after the SVAMP and TabMWP CRITIC runs: Figure 2 then also draws those datasets if their files exist.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.critic_eval import get_metrics

OURS, PAPER, E3 = "#257de0", "#f47230", "#00b894"       # validated categorical slots 1-3
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PAPER_T9 = {  # CRITIC Appendix D.5, Table 9, LLaMA-2-7B
    "gsm8k": {"Vanilla": 6.5, "PoT": 18.7, "CRITIC": 20.7, "CRITIC*": 24.3},
    "svamp": {"Vanilla": 40.7, "PoT": 45.0, "CRITIC": 45.3, "CRITIC*": 51.3},
    "tabmwp": {"Vanilla": 21.2, "PoT": 36.3, "CRITIC": 41.0, "CRITIC*": 55.3},
}
PHASE3_FILES = {
    "gsm8k": ("gsm8k_test_n200_direct_batched.jsonl", "gsm8k_test_n200_pot_batched.jsonl"),
    "svamp": ("svamp_test_n200_direct_batched.jsonl", "svamp_test_n200_pot_batched.jsonl"),
    "tabmwp": ("tabmwp_test_n200_direct_v2.jsonl", "tabmwp_test_n200_pot_v2.jsonl"),
}
NAMES = {"gsm8k": "GSM8K", "svamp": "SVAMP", "tabmwp": "TabMWP"}
# First CRITIC run (_r4, GSM8K example 1 dropped): from reports/reproduction_notes.md, Phase 4 run log
R4 = {"final": 14.0, "broken": 8, "fixed": 3, "changed": 90.6}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def label_bars(ax, bars, fmt="{:.1f}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=INK)


def figure1(results, out):
    groups, ours, paper = [], [], []
    for ds, (f_van, f_pot) in PHASE3_FILES.items():
        for method, f in (("Vanilla", f_van), ("PoT", f_pot)):
            rows = load(os.path.join(results, f))
            groups.append(f"{NAMES[ds]}\n{method}")
            ours.append(100 * sum(r["is_correct"] for r in rows) / len(rows))
            paper.append(PAPER_T9[ds][method])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = range(len(groups)); w = 0.38
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], ours, w, color=OURS, label="Ours (200 questions, 4-bit)")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], paper, w, color=PAPER, label="Paper (Table 9, full test set)")
    label_bars(ax, b1); label_bars(ax, b2)
    ax.set_xticks(list(x)); ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylabel("Accuracy (%)", color=INK); ax.set_ylim(0, 55)
    ax.set_title("Phase 3 baselines: LLaMA-2-7B, ours vs paper", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax); fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_phase3_baselines.png"), dpi=300); plt.close(fig)


def figure2(results, out):
    datasets = [ds for ds in PHASE3_FILES if os.path.exists(os.path.join(results, f"{ds}_test_n200_critic_r4k.jsonl"))]
    fig, axes = plt.subplots(1, len(datasets), figsize=(max(6.4, 4.4 * len(datasets)), 4.8), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        rounds = [0, 1, 2, 3, 4]
        ends = []                                     # end-of-line values, labelled below without overlap
        for method, color, name in (("critic", OURS, "E4 CRITIC"), ("critic_no-tool", E3, "E3 no tool")):
            f = os.path.join(results, f"{ds}_test_n200_{method}_r4k.jsonl")
            if not os.path.exists(f):
                continue
            rows = load(f)
            c, o = get_metrics(rows), get_metrics(rows, oracle=True)
            ax.plot(rounds, c, color=color, linewidth=2, marker="o", markersize=5, label=f"{name}: CRITIC")
            ax.plot(rounds, o, color=color, linewidth=2, linestyle="--", marker="o", markersize=5,
                    markerfacecolor="white", label=f"{name}: CRITIC* (oracle)")
            ends += [c[-1], o[-1]]
        p = PAPER_T9[ds]
        ax.scatter([-0.45], [p["PoT"]], marker="D", s=36, facecolor="white", edgecolor=PAPER, linewidth=1.5,
                   zorder=3, label="Paper PoT (start)")
        ax.annotate(f"paper PoT {p['PoT']}", (-0.45, p["PoT"]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=MUTED)
        ax.scatter([4.45, 4.45], [p["CRITIC"], p["CRITIC*"]], marker="D", s=36, color=PAPER, zorder=3,
                   label="Paper CRITIC / CRITIC* (round 4)")
        # label our round-4 values, pushed apart so close values (e.g. 33.5 and 33.0) do not overlap
        lo, hi = ax.get_ylim(); gap = 0.045 * (hi - lo); placed = []
        for v in sorted(set(ends)):
            y = max([v] + [q + gap for q in placed[-1:]])
            placed.append(y)
            ax.annotate(f"{v:.1f}", (4, v), xytext=(4.12, y), textcoords="data", va="center", fontsize=8, color=INK)
        ax.annotate(f"paper {p['CRITIC']}", (4.45, p["CRITIC"]), xytext=(-8, -12), textcoords="offset points", ha="right", fontsize=7.5, color=MUTED)
        ax.annotate(f"paper {p['CRITIC*']}", (4.45, p["CRITIC*"]), xytext=(-8, 4), textcoords="offset points", ha="right", fontsize=7.5, color=MUTED)
        ax.set_xticks(rounds); ax.set_xticklabels(["0\n(PoT)", "1", "2", "3", "4"])
        ax.set_xlim(-0.7, 4.9); ax.set_xlabel("Correction round", color=INK); ax.set_ylabel("Accuracy (%)", color=INK)
        ax.set_title(f"{NAMES[ds]}: accuracy after each CRITIC round", loc="left", fontsize=11, color=INK)
        style(ax)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(out, "fig2_critic_by_round.png"), dpi=300); plt.close(fig)


def figure3(results, out):
    from scripts.summarize_critic import summarize
    s = summarize(load(os.path.join(results, "gsm8k_test_n200_critic_r4k.jsonl")))
    runs = ["Run _r4\n(example 1 dropped)", "Run _r4k\n(example 1 kept)"]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(8.5, 3.2))
    panels = (
        (a1, [R4["final"], s["final_accuracy"]], "Final accuracy (%)\ndotted line = PoT start, 16.5", "{:.1f}", 16.5),
        (a2, [R4["broken"], s["right_to_wrong"]], "Correct answers broken\n(of 33)", "{:.0f}", None),
        (a3, [R4["changed"], s["code_changed_%_of_rounds"]], "Rounds where code\nwas rewritten (%)", "{:.1f}", None),
    )
    for ax, vals, title, fmt, pot in panels:
        bars = ax.bar([0, 1], vals, 0.6, color=[MUTED, OURS])
        label_bars(ax, bars, fmt)
        if pot is not None:
            ax.axhline(pot, color=INK, linewidth=1, linestyle=":")
        ax.set_xticks([0, 1]); ax.set_xticklabels(runs, fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.set_ylim(0, max(vals) * 1.25)
        style(ax)
    fig.suptitle("GSM8K E4 CRITIC: keeping the one 'correct program' example", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_prompt_example_effect.png"), dpi=300); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder with the .jsonl results files")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    figure1(a.results, a.out); figure2(a.results, a.out); figure3(a.results, a.out)
    print("saved:", sorted(f for f in os.listdir(a.out) if f.endswith(".png")))

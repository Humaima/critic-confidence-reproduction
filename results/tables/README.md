# Results tables

All our numbers: **LLaMA-2-7B** (`meta-llama/Llama-2-7b-hf`), **4-bit NF4**, the same random **200 test
questions** per dataset (`seed=0`), scored with the CRITIC repo's rules (`src/evaluation/critic_eval.py`,
`answers_match` for TabMWP). Paper numbers: CRITIC Appendix D.5, **Table 9 (LLaMA-2-7B)**, full test sets.
With 200 questions the margin of error is about ±5 points near 17% and ±7 near 45%.
"-" = not reported, "pending" = run not done yet, "Phase 5" = filled by the gate experiments.

> The paper's main math table (**Table 2**) reports LLaMA-2-**70B**: PoT 59.3 / 82.0 / 59.0, CRITIC 62.3 / 84.7 / 75.0,
> CRITIC* 72.0 / 91.3 / 92.0 (GSM8K / SVAMP / TabMWP; checked against the paper on 2026-12-03).
> We reproduce the **7B** results from Appendix D.5, Table 9, as planned.
> The paper reports **no "CRITIC w/o Tool" result for any LLaMA-2 model** (Table 2 has it only for Text-Davinci-003
> and ChatGPT; Table 9 has only Vanilla, PoT, CRITIC, CRITIC*). Our E3 column therefore has no paper number;
> for direction only: without the tool, Text-Davinci-003 drops below PoT on GSM8K (68.3 vs 70.1) and ChatGPT gains less than with the tool (77.0 vs 78.2).

## Table A - Reproduction results (accuracy %)

| Dataset | Vanilla (E1) | PoT (E2) | CRITIC w/o Tool (E3), no paper number | Original CRITIC (E4) | Paper CRITIC | CRITIC* ours | Paper CRITIC* |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K | 3.0 (paper 6.5) | 16.5 (paper 18.7) | 17.0 | **18.0** | 20.7 | 22.0 | 24.3 |
| SVAMP | 42.5 (paper 40.7) | 43.0 (paper 45.0) | pending | pending | 45.3 | pending | 51.3 |
| TabMWP | 27.0 (paper 21.2) | 27.0 (paper 36.3) | pending | pending | 41.0 | pending | 55.3 |

## Table B - Novel contribution (accuracy %)

| Dataset | Original CRITIC | Confidence-aware CRITIC | Improvement |
| --- | --- | --- | --- |
| GSM8K | 18.0 | Phase 5 | Phase 5 |
| SVAMP | pending | Phase 5 | Phase 5 |
| TabMWP | pending | Phase 5 | Phase 5 |

## Table C - Correction analysis (GSM8K, 200 questions)

| Metric | Original CRITIC (E4) | CRITIC w/o Tool (E3) | Proposed method |
| --- | --- | --- | --- |
| Initial accuracy (PoT) | 16.5% | 16.5% | 16.5% |
| Final accuracy | 18.0% | 17.0% | Phase 5 |
| Correction success rate (wrong -> right) | 4.8% (8 of 167) | 3.6% (6 of 167) | Phase 5 |
| Regression rate (right -> wrong) | 15.2% (5 of 33) | 15.2% (5 of 33) | Phase 5 |
| Accepted revisions (code changed, % of 800 rounds) | 63.5% (all accepted, no gate) | 71.0% (all accepted, no gate) | Phase 5 |
| Rejected revisions | 0 (no gate) | 0 (no gate) | Phase 5 |
| Average tool calls per question | 5.0 (1 PoT + 4 rounds) | 5.0 (code is still run for scoring) | Phase 5 |
| Average tokens per question | 26,077 | 28,505 | Phase 5 |
| Average latency per question | 124.7 s | 127.8 s | Phase 5 |

Accuracy after each round (round 0 = PoT), GSM8K:

| Round | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| E4 CRITIC | 16.5 | 17.0 | 17.0 | 17.5 | 18.0 |
| E4 CRITIC* (oracle) | 16.5 | 18.5 | 20.5 | 21.5 | 22.0 |
| E3 CRITIC w/o tool | 16.5 | 17.5 | 16.5 | 16.5 | 17.0 |
| E3 CRITIC* (oracle) | 16.5 | 19.0 | 20.0 | 21.0 | 22.5 |

Superseded first run (`_r4`, dropped the only correct-program few-shot example): E4 final 14.0%,
regression 24.2% (8 of 33), code changed in 90.6% of rounds. See `reports/reproduction_notes.md`.

## Table D - Confidence threshold ablation (Phase 5, dev questions only)

| Threshold | Accuracy | Correction success | Regression | Acceptance rate |
| --- | --- | --- | --- | --- |
| Threshold 1 | Phase 5 | Phase 5 | Phase 5 | Phase 5 |
| Threshold 2 | Phase 5 | Phase 5 | Phase 5 | Phase 5 |
| Threshold 3 | Phase 5 | Phase 5 | Phase 5 | Phase 5 |

## Prompt overlap note

Test questions that also appear in the few-shot prompts. Verified by
`scripts/check_prompt_overlap.py`, which does **exact substring matching** on
lower-cased, punctuation-stripped, whitespace-collapsed text. TabMWP questions
have their loader-added `"Please select from the following options: [...]"`
suffix stripped before matching, since that suffix is not present in the prompt
files.

| Dataset | Overlapping questions (full test set) | In our 200-question pilots | Effect on pilot scores |
|---|---|---|---|
| GSM8K | 7 | in the 200-question pilot: only gsm8k_19 | changes a pilot score by at most 0.5 points |
| SVAMP | 3 | in the 200-question pilot: only svamp_507 | changes a pilot score by at most 0.5 points |
| TabMWP | 2 | in the 200-question pilot: none | no effect |

**Overlap IDs:**

- **GSM8K (7):** 0, 1, 2, 4, 5, 19, 97
- **SVAMP (3):** 501, 507, 790
- **TabMWP (2):** tabmwp_16, tabmwp_54 (PromptPG problem ids, current loader; the earlier 0, 1, 624 were running-counter ids from before commit 073e8d5)

> **Discrepancy vs the starter guide:** it estimated 9 / 3 / 3 overlaps; our exact-substring method finds 7 / 3 / 2 (TabMWP 2 since the choice wording was aligned with the prompt). The GSM8K difference is
> likely due to matcher strictness - word-overlap or manual checking catches
> near-matches (formatting variations) or false positives (bag-of-words matches
> where words are scattered across prompts but the question itself is not
> contiguous). We use the exact method as our conservative, reproducible primary
> count. Regardless of the exact number, keeping overlapping test questions makes
> our numbers directly comparable to the paper; we also report overlap-removed
> accuracy as a robustness check.

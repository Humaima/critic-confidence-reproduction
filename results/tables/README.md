# Results tables

How to read these tables:

- All our numbers use **LLaMA-2-7B** (`meta-llama/Llama-2-7b-hf`) in **4-bit**, on the same random **200 test questions** per dataset (`seed=0`).
- Answers are checked with the CRITIC repo's own rules (`src/evaluation/critic_eval.py`, plus `answers_match` for TabMWP).
- Paper numbers come from the CRITIC paper, Appendix D.5, **Table 9 (LLaMA-2-7B)**, on the full test sets.
- With 200 questions a single score can be off by chance by about ±5 points near 17% and ±7 points near 45%.
- "-" means the paper does not report it. Our contribution, the confidence gate (E5), is in Tables B, D and E.

A note on the paper: its main math table (**Table 2**) uses the much bigger LLaMA-2-**70B** (PoT 59.3 / 82.0 / 59.0, CRITIC 62.3 / 84.7 / 75.0, CRITIC* 72.0 / 91.3 / 92.0 for GSM8K / SVAMP / TabMWP; checked on 2026-12-03). We reproduce the **7B** numbers from Table 9, as planned. The paper has **no "CRITIC without tool" number for any LLaMA-2 model**. Table 2 only has it for Text-Davinci-003 and ChatGPT: without the tool, Text-Davinci-003 falls below PoT on GSM8K (68.3 vs 70.1) and ChatGPT gains less (77.0 vs 78.2). So our E3 column has nothing to compare against.

## Table A: Reproduction results (accuracy %)

| Dataset | Vanilla (E1) | PoT (E2) | CRITIC without tool (E3), no paper number | CRITIC (E4) | Paper CRITIC | CRITIC* ours | Paper CRITIC* |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GSM8K | 3.0 (paper 6.5) | 16.5 (paper 18.7) | 17.0 | **18.0** | 20.7 | 22.0 | 24.3 |
| SVAMP | 42.5 (paper 40.7) | 43.0 (paper 45.0) | 40.0 | **39.0** | 45.3 | 46.5 | 51.3 |
| TabMWP | 27.0 (paper 21.2) | 27.0 (paper 36.3) | 33.0 | **33.5** | 41.0 | 45.0 | 55.3 |

Change from PoT (ours / paper):

| Dataset | CRITIC | CRITIC* |
| --- | --- | --- |
| GSM8K | +1.5 / +2.0 | +5.5 / +5.6 |
| SVAMP | -4.0 / +0.3 | +3.5 / +6.3 |
| TabMWP | +6.5 / +4.7 | +18.0 / +19.0 |

## Table B: Our contribution (accuracy %)

| Dataset | Original CRITIC | Confidence-aware CRITIC | Improvement |
| --- | --- | --- | --- |
| GSM8K | 18.0 | 18.5 | +0.5 (8 won, 7 lost, p = 1.00) |
| SVAMP | 39.0 | **44.0** | **+5.0** (11 won, 1 lost, p = 0.006) |
| TabMWP | 33.5 | 31.5 | -2.0 (20 won, 24 lost, p = 0.65) |
| Mean | 30.2 | 31.3 | +1.2 |

Confidence-aware CRITIC (E5) is CRITIC with the confidence gate at margin 0.1, chosen on dev questions only (Table D). "Won" means right with the gate and wrong without it; "lost" is the other way round. Only the SVAMP gain is clear; the other two are within chance. The gate broke **no** right answers on any dataset (CRITIC broke 5, 10 and 16). Details in Table E.

## Table C: What CRITIC did to each answer

"Fixed" means wrong after PoT and right after CRITIC. "Broken" means right after PoT and wrong after CRITIC. The success rate is fixed out of all wrong PoT answers; the regression rate is broken out of all right PoT answers. "p" is the chance that the fixed-vs-broken split is just luck (sign test on the same 200 questions); below 0.05 means the change is probably real.

### E4: CRITIC with the tool

| Metric | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- |
| Starting accuracy (PoT) | 16.5% (33 right) | 43.0% (86 right) | 27.0% (54 right) |
| Final accuracy | 18.0% | 39.0% | 33.5% |
| Fixed (wrong -> right) | 8 of 167 (4.8%) | 2 of 114 (1.8%) | 29 of 146 (19.9%) |
| Broken (right -> wrong), the regression rate | 5 of 33 (15.2%) | 10 of 86 (11.6%) | 16 of 54 (29.6%) |
| Net change | +3 | -8 | +13 |
| p (is it luck?) | 0.58 (could be luck) | 0.04 (probably real) | 0.07 (borderline) |
| Rounds where the code changed (all accepted, no gate yet) | 63.5% | 57.4% | 81.8% |
| Rejected changes | 0 (no gate) | 0 (no gate) | 0 (no gate) |
| Tool calls per question | 5.0 | 5.0 | 5.0 |
| Tokens per question | 26,077 | 15,626 | 21,052 |
| Seconds per question | 124.7 | 56.7 | 74.3 |

### E3: CRITIC without the tool

| Metric | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- |
| Starting accuracy (PoT) | 16.5% | 43.0% | 27.0% |
| Final accuracy | 17.0% | 40.0% | 33.0% |
| Fixed (wrong -> right) | 6 of 167 (3.6%) | 6 of 114 (5.3%) | 25 of 146 (17.1%) |
| Broken (right -> wrong), the regression rate | 5 of 33 (15.2%) | 12 of 86 (14.0%) | 13 of 54 (24.1%) |
| Net change | +1 | -6 | +12 |
| p (is it luck?) | 1.00 | 0.24 | 0.07 |
| Rounds where the code changed | 71.0% | 69.2% | 79.4% |
| Tool calls per question (code is still run to score it) | 5.0 | 5.0 | 5.0 |
| Tokens per question | 28,505 | 15,099 | 20,367 |
| Seconds per question | 127.8 | 54.0 | 72.6 |

CRITIC with the confidence gate (E5) is in Table E, with the same metrics plus the accepted and rejected changes.

## Accuracy after each round (round 0 = PoT)

CRITIC* (the best case) stops at the first right answer, so it can only go up.

| Dataset | Method | Round 0 | Round 1 | Round 2 | Round 3 | Round 4 |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K | E4 CRITIC | 16.5 | 17.0 | 17.0 | 17.5 | 18.0 |
| GSM8K | E4 CRITIC* | 16.5 | 18.5 | 20.5 | 21.5 | 22.0 |
| GSM8K | E3 CRITIC | 16.5 | 17.5 | 16.5 | 16.5 | 17.0 |
| GSM8K | E3 CRITIC* | 16.5 | 19.0 | 20.0 | 21.0 | 22.5 |
| SVAMP | E4 CRITIC | 43.0 | 40.0 | 40.0 | 40.5 | 39.0 |
| SVAMP | E4 CRITIC* | 43.0 | 44.5 | 44.5 | 45.0 | 46.5 |
| SVAMP | E3 CRITIC | 43.0 | 40.0 | 40.5 | 40.0 | 40.0 |
| SVAMP | E3 CRITIC* | 43.0 | 45.0 | 46.5 | 47.0 | 47.5 |
| TabMWP | E4 CRITIC | 27.0 | 28.0 | 30.5 | 31.5 | 33.5 |
| TabMWP | E4 CRITIC* | 27.0 | 34.5 | 40.5 | 43.0 | 45.0 |
| TabMWP | E3 CRITIC | 27.0 | 28.0 | 30.0 | 33.5 | 33.0 |
| TabMWP | E3 CRITIC* | 27.0 | 33.5 | 38.0 | 44.0 | 46.0 |

Our first GSM8K run (`_r4`, not used) left out the only "the code is correct" example from the prompt. It ended at 14.0% with 24.2% of right answers broken (8 of 33) and code changed in 90.6% of rounds. Details in `reports/reproduction_notes.md`.

## Table D: Choosing the gate margin (Phase 5, dev questions only)

I chose the margin on 200 **dev** questions per dataset, never on the test questions. Plain CRITIC (E4) ran once on the dev questions, the model scored the confidence of every program, and `scripts/tune_gate.py` replayed the gate for each margin. A change is kept only if its confidence beats the kept program's by at least the margin. The files are in `results/dev/` and the full output is in `results/tables/gate_margins.json`.

**Summary (accuracy %, dev):**

| Method | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- |
| PoT (start) | 16.0 | 43.5 | 36.0 |
| Plain CRITIC (margin -1) | 16.0 | 38.5 | 39.0 |
| Crash-fix only (margin 99, no confidence) | 16.0 | 43.5 | 39.5 |
| **Gate, margin 0.1 (chosen)** | **16.5** | **44.0** | **40.5** |
| Any round right (upper limit, CRITIC*-style) | 22.0 | 46.0 | 50.5 |
| Confidence AUROC (0.5 = guessing) | 0.648 | 0.621 | 0.587 |

**Every margin** (accuracy / wrong answers fixed / right answers broken / regression %):

| Margin | GSM8K acc / fixed / broken / regr. % | SVAMP acc / fixed / broken / regr. % | TabMWP acc / fixed / broken / regr. % | Mean acc |
| --- | --- | --- | --- | --- |
| -1 (plain CRITIC) | 16.0 / 9 / 9 / 28.1 | 38.5 / 4 / 14 / 16.1 | 39.0 / 20 / 14 / 19.4 | 31.17 |
| 0 | 16.5 / 6 / 5 / 15.6 | 40.5 / 4 / 10 / 11.5 | 40.5 / 12 / 3 / 4.2 | 32.50 |
| 0.02 | 15.5 / 3 / 4 / 12.5 | 42.0 / 3 / 6 / 6.9 | 41.0 / 11 / 1 / 1.4 | 32.83 |
| 0.05 | 16.0 / 1 / 1 / 3.1 | 42.5 / 2 / 4 / 4.6 | 40.5 / 10 / 1 / 1.4 | 33.00 |
| **0.1 (chosen)** | 16.5 / 1 / 0 / 0.0 | 44.0 / 1 / 0 / 0.0 | 40.5 / 9 / 0 / 0.0 | 33.67 |
| 0.15 | 16.5 / 1 / 0 / 0.0 | 43.5 / 0 / 0 / 0.0 | 40.5 / 9 / 0 / 0.0 | 33.50 |
| 0.2 | 16.5 / 1 / 0 / 0.0 | 43.5 / 0 / 0 / 0.0 | 39.5 / 7 / 0 / 0.0 | 33.17 |
| 0.3 | 16.0 / 0 / 0 / 0.0 | 43.5 / 0 / 0 / 0.0 | 39.5 / 7 / 0 / 0.0 | 33.00 |
| 99 (crash-fix only) | 16.0 / 0 / 0 / 0.0 | 43.5 / 0 / 0 / 0.0 | 39.5 / 7 / 0 / 0.0 | 33.00 |

What I take from it:
- I use **one margin, 0.1, for all three datasets**. It has the best mean dev accuracy (33.67). Picking a margin per dataset fitted noise: when I split dev in half at random, GSM8K's best margin kept changing.
- At 0.1 no right answer is broken on dev (regression 0%, plain CRITIC: 16-28%), and SVAMP goes from 38.5 to 44.0.
- But the gate keeps only 4-8% of the answer changes. The crash-fix-only rule, which uses no confidence at all, is almost as good (1, 1 and 2 questions fewer). The confidence score is weak (AUROC 0.59-0.65), so most of the gain comes from blocking changes.
- These numbers come from a replay, so they are an estimate. The number I report is a real gated run on the test questions (Table E, step 5.5).
- **Second estimator (step 4).** I also scored the dev files with a yes/no prompt (`prompts/confidence/yesno.md`, files `*_conf_yesno.jsonl`). Its AUROC was 0.689 / 0.616 / 0.561 (mean 0.622 vs 0.619), and its best shared margin (0.02) gave the same mean dev accuracy (33.67). My rule, fixed before the run, needed +0.03 AUROC and no loss in accuracy, so I kept the options estimator with margin 0.1 (`results/tables/final_gate_choice.json`).

## Table E: CRITIC with the confidence gate (E5) on the test questions

This is the result I report for the gate. It is a real gated CRITIC run (notebook `06_phase5_gated_test.ipynb`, 2026-12-13/14) on the same 200 test questions and the same PoT answers as E4, with the same settings (4 rounds, temperature 0.5, `_r4k` prompts). The only difference from E4 is the gate: options estimator (A/B/C/D), margin 0.1, both chosen on dev before this run (`results/tables/final_gate_choice.json`). The files are in `results/test/`.

| Metric | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- |
| PoT (start) | 16.5 | 43.0 | 27.0 |
| E4 plain CRITIC | 18.0 | 39.0 | **33.5** |
| Crash-fix only (estimate, no confidence) | 16.5 | 43.0 | 32.0 |
| **E5 CRITIC + gate** | **18.5** | **44.0** | 31.5 |
| E5 CRITIC* (best case) | 18.5 | 44.5 | 33.0 |
| Fixed (wrong -> right), E4 / E5 | 8 / 4 | 2 / 2 | 29 / 9 |
| Broken (right -> wrong), E4 / E5 | 5 / **0** | 10 / **0** | 16 / **0** |
| Regression rate, E4 / E5 | 15.2% / **0%** | 11.6% / **0%** | 29.6% / **0%** |
| E5 vs E4 (won / lost, sign test p) | 8 / 7, p = 1.00 | 11 / 1, p = 0.006 | 20 / 24, p = 0.65 |
| E5 vs PoT (fixed / broken, sign test p) | 4 / 0, p = 0.13 | 2 / 0, p = 0.50 | 9 / 0, p = 0.004 |
| Gate: changes accepted / rejected | 18 / 223 | 8 / 83 | 54 / 431 |
| Rounds where the code changed | 67.8% | 60.9% | 82.2% |
| Tokens per question | 26,178 | 15,597 | 21,000 |
| Seconds per question | 120.5 | 52.8 | 77.5 |

"Crash-fix only" keeps a new program only when it fixes a program that crashed; it uses no confidence. It is replayed on the E4 test files, so it is an estimate. "Accepted / rejected" counts every change of code except those that kept the same answer.

**Did the confidence pick the right changes?** These are the decisions made by the margin rule, that is, changes to a different answer between two programs that both ran:

| Proposed new answer | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- |
| Right: accepted | 2 of 12 (17%) | 3 of 5 (60%) | 5 of 42 (12%) |
| Wrong: accepted | 9 of 142 (6%) | 5 of 65 (8%) | 23 of 142 (16%) |

What I take from it:
- **The gate stops CRITIC from breaking right answers.** 0 broken on all three datasets, against 5, 10 and 16 for plain CRITIC. This is the main claim of the project, and it holds on test.
- **Accuracy goes up only where CRITIC used to hurt.** SVAMP: 39.0 -> 44.0 (p = 0.006), back above PoT. GSM8K: +0.5, within chance.
- **On TabMWP the gate costs accuracy** (33.5 -> 31.5, within chance). Plain CRITIC fixes many TabMWP answers (29), and the gate blocked most of these good fixes too: it kept only 9. Here the confidence does not separate right from wrong at all: it accepted right answers less often (12%) than wrong ones (16%). Dev showed the same warning: TabMWP had the weakest confidence (AUROC 0.587).
- **The confidence adds little over the simple rule.** Against crash-fix only, E5 is +2.0, +1.0 and -0.5 points. On GSM8K and SVAMP the confidence does prefer right answers (17% vs 6%, 60% vs 8%), but there are few right proposals to keep.
- **Next step:** a better confidence signal is what would let the gate keep TabMWP's good fixes. The yes/no prompt I tried on dev was no better (Table D).
- **Robustness check (exact matching).** The official scoring also accepts gold/100 and gold*100 with rounding (an answer of 0 counts as right for a gold answer of 4). Scored with exact matching, E4 -> E5 is 17.5 -> 17.0 (GSM8K), 38.0 -> 43.5 (SVAMP) and 30.0 -> 30.0 (TabMWP), and E5 still breaks 0 right answers (E4: 4, 11, 15). So the main claims hold, and the GSM8K and TabMWP differences are ties. Made by `python -m scripts.make_phase5_figures`; details in `reports/reproduction_notes.md` (Phase 5, point 10).

## Test questions that also appear in the prompts

Some test questions are also used as worked examples in the few-shot prompts. `scripts/check_prompt_overlap.py` finds them by exact text matching (after lower-casing, removing punctuation and extra spaces). For TabMWP it first removes the option list the loader adds to the question, because the prompt files do not have it.

| Dataset | Overlapping questions (full test set) | In our 200-question pilot | Effect on pilot scores |
| --- | --- | --- | --- |
| GSM8K | 7 | only `gsm8k_19` | at most 0.5 points |
| SVAMP | 3 | only `svamp_507` | at most 0.5 points |
| TabMWP | 2 | none | none |

The overlapping ids:

- **GSM8K (7):** 0, 1, 2, 4, 5, 19, 97
- **SVAMP (3):** 501, 507, 790
- **TabMWP (2):** tabmwp_16, tabmwp_54 (PromptPG problem ids from the current loader; the old 0, 1, 624 were counter ids from before commit 073e8d5)

The starter guide estimated 9 / 3 / 3. Our exact matching finds 7 / 3 / 2. The GSM8K difference most likely comes from how strict the matching is: looser matching also counts near-matches with small formatting differences, or false matches where the words are spread across different examples. We use the exact count because it is strict and easy to repeat. Either way, we keep these questions so our numbers stay comparable with the paper, and we can report scores without them as a check.

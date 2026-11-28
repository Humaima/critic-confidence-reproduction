# Results tables

Reference numbers are from the CRITIC paper (ICLR 2024). Our reproduction uses
**LLaMA-2-7B** (`meta-llama/Llama-2-7b-hf`, base checkpoint - the paper does not
name the checkpoint). Our numbers are filled by Member 1's runs and scored with
`src/evaluation/metrics.py`.

## Table A - Main accuracy (PoT -> CRITIC)

| Method | GSM8K | SVAMP | TabMWP |
|---|---|---|---|
| Vanilla | | | |
| PoT | | | |
| CRITIC w/o tool | | | |
| CRITIC | | | |
| **Paper - LLaMA-2-70B (Table 2, main)** | 62.3 (+3.0) | 84.7 (+2.7) | 75.0 (+16.0) |
| **Paper - CRITIC* LLaMA-2-70B** | 72.0 (+12.7) | 91.3 (+9.3) | 92.0 (+32.3) |

> **Model mismatch:** the paper's main-body math table reports LLaMA-2-**70B**,
> not 7B. Per the starter guide we reproduce with LLaMA-2-**7B**. The paper's
> appendix (Table 9) reports 7B / 13B numbers - to be transcribed for a stricter
> comparison once extracted from the PDF.

## Table B - Correction analysis (CRITIC vs our gate)

| Method | Correction success % | Regression % | Acceptance % |
|---|---|---|---|
| CRITIC | | | |
| CRITIC + confidence gate (ours) | | | |

## Table C - Ablations

| Variant | GSM8K | SVAMP | TabMWP |
|---|---|---|---|
| CRITIC | | | |
| CRITIC w/o tool | | | |
| CRITIC* (oracle upper bound) | | | |

## Table D - Per-iteration accuracy

| Iteration | GSM8K | SVAMP | TabMWP |
|---|---|---|---|
| 0 | | | |
| 1 | | | |
| 2 | | | |
| 3 | | | |

## Prompt overlap note

Test questions that also appear in the few-shot prompts. Verified by
`scripts/check_prompt_overlap.py`, which does **exact substring matching** on
lower-cased, punctuation-stripped, whitespace-collapsed text. TabMWP questions
have their loader-added `"Please select from the following options: [...]"`
suffix stripped before matching, since that suffix is not present in the prompt
files.

| Dataset | Overlapping questions | With overlap (main score) | Without overlap |
|---|---|---|---|
| GSM8K | 7 | (fill after runs) | (fill after runs) |
| SVAMP | 3 | (fill after runs) | (fill after runs) |
| TabMWP | 3 | (fill after runs) | (fill after runs) |

**Overlap IDs:**

- **GSM8K (7):** 0, 1, 2, 4, 5, 19, 97
- **SVAMP (3):** 501, 507, 790
- **TabMWP (3):** 0, 1, 624

> **Discrepancy vs `reports/reproduction_notes.md`:** that note reports 9 / 3 / 3
> overlaps; our exact-substring method finds 7 / 3 / 3. The GSM8K difference is
> likely due to matcher strictness - word-overlap or manual checking catches
> near-matches (formatting variations) or false positives (bag-of-words matches
> where words are scattered across prompts but the question itself is not
> contiguous). We use the exact method as our conservative, reproducible primary
> count. Regardless of the exact number, keeping overlapping test questions makes
> our numbers directly comparable to the paper; we also report overlap-removed
> accuracy as a robustness check.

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

Test questions that also appear in the few-shot prompts (text-match, verified by
`scripts/check_prompt_overlap.py`):

| Dataset | Overlapping questions | With overlap (main score) | Without overlap |
|---|---|---|---|
| GSM8K | 9 | (fill after runs) | (fill after runs) |
| SVAMP | 3 | (fill after runs) | (fill after runs) |
| TabMWP | 3 | (fill after runs) | (fill after runs) |

We keep these questions in the main score (comparable to the paper) and also
report overlap-removed accuracy as a robustness check.

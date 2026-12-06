# Paper notes: CRITIC (ICLR 2024)

CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing. [arXiv 2305.11738](https://arxiv.org/abs/2305.11738)

Our notes while reading, with page numbers so we can find things again. Items marked **to check** are still open: we have not confirmed them in the PDF yet.

## The idea in two sentences

A language model gives an answer, then uses a tool (for math, a Python interpreter) to check it and writes a critique of its own answer. It then writes a better answer using that critique, and repeats this a few times.

## Algorithm 1 and Section 3 (p. 4-5)

- **Verify:** the model looks at its answer together with the tool's feedback (for math: did the program run, and what number did it print) and writes a critique.
- **Correct:** the model writes a new answer from the question, its previous answer and the critique.
- **Stop:** stop when the answer stops changing, or after the maximum number of rounds.

## Section 4.2: Math program synthesis (p. 7)

What the official code does (checked in `scripts/run_program_critic.sh` and `src/program/critic.py`):

- **First answer:** a Python program (Program-of-Thought), greedy decoding.
- **Corrections:** sampling with temperature 0.5. The critique can be up to 500 tokens and the new program up to 400.
- **Rounds and stop rule:** 4 rounds are always generated. When scoring, an answer is frozen once it is the same 3 times in a row (it did not change twice).
- **Scoring:** exact match after rounding (`finqa_equal`), which also accepts the answer x100 or /100 for percentages.
- **CRITIC\*:** an "oracle" version that stops at the first right answer. It uses the correct answer, so it is a best case, not a real method.

## Appendix D.1: Can the model check itself? (p. 24)

The paper asks the model to rate its own answer with four options and turns the option probabilities into a confidence score. This is the idea we build on in Phase 5.

- Option wording: **to check** on p. 24. Our Phase 5 draft uses (A) absolutely correct, (B) probably correct, (C) probably wrong, (D) absolutely wrong.
- Weights: **to check** on p. 24. Our draft weights them 4, 3, 2, 1 and takes the probability-weighted average.

## Appendix D.2.2: Error analysis, Table 7 (p. 25-26)

- Which model was analysed: **to check** (we think it is not LLaMA-2-7B).
- What the numbers mean (363 errors, 32.2%, 14.3%, -4.3 points): **to check**. Our reading so far: of 363 wrong answers, CRITIC fixed about a third, and about 14% of its corrections made a right answer wrong. If that is right, it is the paper's own evidence for the regression problem our project targets.

## Appendix D.5, Table 9: LLaMA-2-7B (p. 27)

These are the numbers we reproduce.

| Method | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- |
| Vanilla | 6.5 | 40.7 | 21.2 |
| PoT | 18.7 | 45.0 | 36.3 |
| CRITIC | 20.7 | 45.3 | 41.0 |
| CRITIC* | 24.3 | 51.3 | 55.3 |

There is no "CRITIC without tool" row for LLaMA-2.

## Table 2 (main paper): math results

Table 2 uses LLaMA-2-**70B**, not 7B (checked 2026-12-03):

| Method | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- |
| PoT | 59.3 | 82.0 | 59.0 |
| CRITIC | 62.3 | 84.7 | 75.0 |
| CRITIC* | 72.0 | 91.3 | 92.0 |

"CRITIC without tool" appears only for Text-Davinci-003 and ChatGPT. Without the tool, Text-Davinci-003 falls below PoT on GSM8K (68.3 vs 70.1) and ChatGPT gains less (77.0 vs 78.2).

## Appendix F.2: Prompts (p. 53-58)

- Our 12 prompt files in `prompts/` are copied unchanged from the official repo.
- Are they the same as the prompts printed in the paper? **To check.**
- Something we found ourselves: in each GSM8K prompt, only example 1 (Janet's wages) shows a program that is already correct and is kept. In SVAMP, examples 2 and 4 do this ("There is no problem with the above code"). All four TabMWP examples fix a wrong program. When we accidentally removed GSM8K example 1, CRITIC broke far more right answers (see `reproduction_notes.md`, Phase 4 point 7).

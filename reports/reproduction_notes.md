# Reproduction notes

This file is our lab notebook. It records every run we did, every place where we had to do something differently from the CRITIC paper, and what we learned. Last updated: 2026-12-14.

## Where we are

| Phase | Experiment | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- | --- |
| 3 | E1 Vanilla | done (3.0) | done (42.5) | done (27.0, `_v2`) |
| 3 | E2 PoT | done (16.5) | done (43.0) | done (27.0, `_v2`) |
| 4 | E3 CRITIC without the tool | done (17.0) | done (40.0) | done (33.0) |
| 4 | E4 CRITIC | done (18.0) | done (39.0) | done (33.5) |
| 5 | E5 CRITIC + confidence gate (margin 0.1) | done (18.5) | done (44.0) | done (31.5) |

All numbers are accuracy in %, on the same 200 test questions per dataset. Phase 4 numbers are from the final runs (files ending `_r4k`).

Phase 3 and 4 results files (`*.jsonl`) are not in git: Phase 3 files are in Google Drive (`MyDrive/critic_results/`) and Phase 4 files are in the Kaggle notebook outputs and my `critic-results` Kaggle dataset. Phase 5 files are in git: dev files in `results/dev/`, test files in `results/test/`.

Phase 4 and Phase 5 are complete. All six `_r4k` files were checked on 2026-12-07 (see the checklist at the end), and Figure 2 now shows all three datasets.

## Where we did things differently from the paper

Most of these are small and do not change the method. The ones that matter most are marked in **bold**.

| Setting | Paper / official code | What we did | Why |
| --- | --- | --- | --- |
| Model | LLaMA-2-7B (exact checkpoint not named) | `meta-llama/Llama-2-7b-hf` | The base model suits the plain few-shot prompts |
| **Precision** | not stated | **4-bit (NF4)** for every run in Phase 3 and 4 | The free T4 GPU has 15 GB, and the full 16-bit model does not fit with room to work |
| How we call the model | OpenAI API | Hugging Face `generate()` on our own GPU | Open model |
| Batching | one question at a time | up to 4 questions at once (max 10,000 tokens per batch) | Speed and memory. We checked it: 196 of 200 GSM8K PoT answers came out the same as one-at-a-time, with the same accuracy |
| Running the code | `exec()` inside the main program, 3 s limit | a separate process, 3 s limit, 1 GB memory limit | Safer: a bad program cannot crash the run |
| First answer | greedy decoding | greedy, max 400 new tokens, stop at a blank line or `---` | same |
| Corrections | temperature 0.5 | temperature 0.5, top_p 1.0 | same |
| Number of corrections | 4 | 4 | same |
| Stop rule | applied after all rounds, in `evaluate.py` | same | same |
| Answer checking (GSM8K, SVAMP) | `finqa_equal` (rounding, also accepts x100 and /100) | same function | same |
| Answer checking (TabMWP) | TabMWP is not in the official code | `answers_match`: fractions are compared as numbers, text is compared ignoring capital letters | TabMWP has text, multiple-choice and fraction answers. Plain matching wrongly marked 48 of 200 of them wrong |
| TabMWP option wording | the prompt examples say `Choose from the the options: [...]` | the same wording (since commit 073e8d5) | to match the examples |
| TabMWP question ids | - | `tabmwp_<PromptPG problem id>` (since commit 073e8d5) | so each question can be traced back to the source file |
| SVAMP test set | not stated | all 1,000 questions; our pilot is a random 200 | SVAMP has no official test split |
| TabMWP test set | not stated | `problems_test1k.json`; our pilot is a random 200 | cost; still to confirm with the instructor |
| **Test size** | full test sets | **the same random 200 questions per dataset** (`n=200, seed=0`) for every method | GPU time. It means our numbers can be off by a few points by chance (see "How sure are we?" below) |
| Dev questions (Phase 5 tuning) | - | GSM8K: 300 train questions; TabMWP: `problems_dev1k.json`; SVAMP: the first 200 questions that are not in the test pilot (fixed 2026-12-07; before, 37 of 200 were also pilot questions) | thresholds must never be tuned on test questions |
| Questions also in the prompts | - | 7 GSM8K, 3 SVAMP and 2 TabMWP test questions also appear in the few-shot examples (`scripts/check_prompt_overlap.py`). Only 2 are in our pilots (`gsm8k_19`, `svamp_507`), so at most 0.5 points | kept, as in the paper |

## How sure are we?

With 200 questions, a score can move by chance. As a rough guide, a single score can be off by about ±3 points near 5%, ±5 points near 17%, and ±7 points near 45%. So a gap from the paper smaller than that is not a real difference.

Comparing two methods on the **same** 200 questions is more precise. There we count how many answers changed from wrong to right and from right to wrong, and check if that split could be luck (a sign test). We use this for CRITIC vs PoT in Phase 4.

## Phase 3 run log (E1 Vanilla, E2 PoT)

All Phase 3 runs: Google Colab, Tesla T4, LLaMA-2-7B in 4-bit, greedy decoding. Files are in Google Drive `MyDrive/critic_results/`. Paper numbers are LLaMA-2-7B on the full test sets (CRITIC Appendix D.5, Table 9). "Sec / question" is the average of the `latency_s` field in each file (all numbers re-checked from the files on 2026-12-03).

| Date | Who | Dataset | Method | n | Batch | Accuracy % | Paper % | Sec / question | File | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-29 | M1 | GSM8K | Vanilla (E1) | 200 | 1 | 3.0 | 6.5 | 1.18 | gsm8k_test_n200_direct.jsonl | a bit below the paper |
| 2026-11-29 | M1 | GSM8K | PoT (E2) | 200 | 1 | 16.5 | 18.7 | 8.81 | gsm8k_test_n200_pot.jsonl | matches |
| 2026-11-29 | M1 | GSM8K | Vanilla (E1) | 200 | 4 | 3.0 | 6.5 | 0.56 | gsm8k_test_n200_direct_batched.jsonl | 197 of 200 answers same as batch 1 |
| 2026-11-29 | M1 | GSM8K | PoT (E2) | 200 | 4 | 16.5 | 18.7 | 7.89 | gsm8k_test_n200_pot_batched.jsonl | 196 of 200 same as batch 1; 96% of programs ran |
| 2026-11-29 | M1 | SVAMP | Vanilla (E1) | 200 | 4 | 42.5 | 40.7 | 0.53 | svamp_test_n200_direct_batched.jsonl | matches |
| 2026-11-29 | M1 | SVAMP | PoT (E2) | 200 | 4 | 43.0 | 45.0 | 3.31 | svamp_test_n200_pot_batched.jsonl | matches |
| 2026-11-29 | M1 | TabMWP | Vanilla (E1) | 200 | 4 | 22.0 | 21.2 | 1.07 | tabmwp_test_n200_direct_batched.jsonl | do not use: old scoring, and the file later got two runs mixed together (399 rows) |
| 2026-11-29 | M1 | TabMWP | PoT (E2) | 200 | 4 | 25.5 | 36.3 | 6.20 | tabmwp_test_n200_pot_batched.jsonl | do not use: same problem |
| 2026-11-29 | M1 | TabMWP | Vanilla (E1) | 200 | 4 | **27.0** | 21.2 | 1.17 | tabmwp_test_n200_direct_v2.jsonl | final: above the paper, within chance |
| 2026-11-29 | M1 | TabMWP | PoT (E2) | 200 | 4 | **27.0** | 36.3 | 6.36 | tabmwp_test_n200_pot_v2.jsonl | final: **9.3 points below the paper**, more than chance |

## What we learned in Phase 3

1. **GSM8K and SVAMP reproduce.** PoT is within chance of the paper on both. The only gap is Vanilla on GSM8K (3.0 vs 6.5). We looked at the raw outputs: every answer is a clean number and the wrong ones are really wrong (only 6 of 194 are within 10% of the right answer). So it is the model being weaker (probably the 4-bit version on mental arithmetic), not our scoring.
2. **Batching does not change the results.** Same accuracy, and 196 of 200 PoT answers are identical. The 4 that differ are tiny 4-bit rounding effects (1 got better, 1 got worse).
3. **Batching hardly makes PoT faster in 4-bit** (8.81 to 7.89 s per question; Vanilla became 2x faster). The 4-bit library has to unpack the weights at every step, so writing long answers stays slow. That is why in Phase 4 we run E4 and E3 at the same time on Kaggle's two GPUs.
4. **TabMWP: after fixing our scoring, a real gap remains.** Our first runs marked 48 of 200 answers wrong by mistake (text answers in lower case vs the model's capital letters, and fractions kept as text). We also used different option wording from the prompt. After the fix (commit 073e8d5) and a clean re-run (`_v2` files): Vanilla 27.0 (paper 21.2), PoT 27.0 (paper 36.3). The remaining errors are real model errors: wrong option, a number where a name was asked, or code that crashes. Likely reasons for the PoT gap: the 4-bit model is weak at turning tables into Python, our 200 questions may differ from the paper's test set, and chance. **Unlike the paper, PoT is no better than Vanilla on TabMWP.** Split by answer type (`_v2` files):

   | TabMWP answer type | n | Vanilla | PoT | PoT programs that ran |
   | --- | --- | --- | --- | --- |
   | number | 152 | 29% | 26% | 95% |
   | text / multiple choice | 36 | 22% | 33% | 81% |
   | fraction | 12 | 17% | 25% | 83% |

   PoT helps with text and fraction questions but is slightly worse on plain number questions. Its programs crash much more on text and fraction questions (19% and 17%) than on numbers (5%). Overall 91.5% of TabMWP programs ran, compared with 96% on GSM8K and 100% on SVAMP. Error types: NameError 8, SyntaxError 4, ValueError 2, IndexError 2, TypeError 1.
5. **Lesson: use a new file name whenever the loader, the prompts or the scoring change.** When we changed the TabMWP ids, the resume feature added a second run to the old file instead of starting a new one (399 rows, and 1 question skipped because a new id happened to equal an old one).

## Phase 4: CRITIC (E4) and CRITIC without the tool (E3)

### Extra settings for Phase 4

| Setting | Paper / official code | What we did | Why |
| --- | --- | --- | --- |
| Hardware | not stated | Kaggle, 2x Tesla T4: E4 on GPU 0 and E3 on GPU 1, as a "Save & Run All (Commit)" run | free GPU that keeps running with the laptop off |
| CRITIC loop | `src/program/critic.py` | `src/methods/critic.py`, copied line by line (same prompt text, same "which program to criticise" rule, same "no change" check, same stop words, 500/400 tokens, temperature 0.5) | same |
| Rounds | always 4 (stop rule applied afterwards) | always 4 | so CRITIC* can use every round |
| Scoring | `evaluate.py`, function `get_metrics` | `src/evaluation/critic_eval.py`, copied line by line (a test checks it agrees with Member 2's `metrics.py`) | same |
| Starting answers | a PoT run of the same model | our Phase 3 PoT files (4-bit, same 200 questions): `gsm8k_test_n200_pot_batched.jsonl`, `svamp_test_n200_pot_batched.jsonl`, `tabmwp_test_n200_pot_v2.jsonl` | same |
| **Fitting into 4,096 tokens** | not needed with GPT-3; not described for LLaMA-2 | LLaMA-2 can only read 4,096 tokens, and its tokenizer turns the same text into more tokens than GPT-3's. The GSM8K prompt alone is about 3,600-3,900 tokens, so with room for a 500-token critique it does not fit in about 92% of rounds. Then we leave out whole examples, **the longest wrong-program example first, and never an example where the program is already correct** (GSM8K example 1; SVAMP examples 2 and 4). In the final runs only GSM8K example 4 was ever left out. SVAMP and TabMWP always fitted (0% shortened) | LLaMA-2's length limit. Each round records which examples were left out (`examples_dropped_which`) |
| Code version | - | all three datasets ran the same code: GSM8K on commit `486f6eb`, SVAMP and TabMWP on `d4e70f9`. The commits in between only changed docs, figures and a notebook name; `src/`, `prompts/` and `tests/` are identical (checked with `git diff`) | results are comparable |

### Phase 4 run log

Paper numbers (LLaMA-2-7B, Table 9), PoT / CRITIC / CRITIC*: GSM8K 18.7 / 20.7 / 24.3, SVAMP 45.0 / 45.3 / 51.3, TabMWP 36.3 / 41.0 / 55.3.
"Broken" = right after PoT, wrong after CRITIC. "Fixed" = wrong after PoT, right after CRITIC. "Regression %" = broken out of all PoT answers that were right. "Code changed %" = rounds where the model wrote a different program. "Shortened %" = rounds where the prompt had to be cut to fit 4,096 tokens. "p" = chance that the fixed-vs-broken split is luck (sign test; below 0.05 means it is probably real).

| Date | Who | Dataset | Method | n | Accuracy by round (round 0 = PoT) | CRITIC % | CRITIC* % | Broken | Fixed | p | Regression % | Code changed % | Shortened % | Sec / question | File | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-01 | M1 | GSM8K | E4 CRITIC | 200 | 16.5, 15.0, 12.5, 13.5, 14.0 | 14.0 | 20.5 | 8 | 3 | - | 24.2 | 90.6 | 91.6 | 133.0 | gsm8k_test_n200_critic_r4.jsonl | do not use: the prompt cutting removed example 1, the only "the code is correct" example |
| 2026-12-01 | M1 | GSM8K | E3 no tool | 200 | 16.5, 16.0, 15.0, 15.5, 15.5 | 15.5 | 22.0 | 10 | 8 | - | 30.3 | 89.5 | 72.0 | 139.0 | gsm8k_test_n200_critic_no-tool_r4.jsonl | do not use: same bug |
| 2026-12-02 | M1 | GSM8K | E4 CRITIC | 200 | 16.5, 17.0, 17.0, 17.5, 18.0 | **18.0** | **22.0** | 5 | 8 | 0.58 | 15.2 | 63.5 | 91.5 (only ex. 4) | 124.7 | gsm8k_test_n200_critic_r4k.jsonl | **final: +1.5 over PoT (paper +2.0)** |
| 2026-12-02 | M1 | GSM8K | E3 no tool | 200 | 16.5, 17.5, 16.5, 16.5, 17.0 | **17.0** | **22.5** | 5 | 6 | 1.00 | 15.2 | 71.0 | 74.9 (only ex. 4) | 127.8 | gsm8k_test_n200_critic_no-tool_r4k.jsonl | final: +0.5 over PoT |
| 2026-12-06 | M1 | SVAMP | E4 CRITIC | 200 | 43.0, 40.0, 40.0, 40.5, 39.0 | **39.0** | **46.5** | 10 | 2 | 0.04 | 11.6 | 57.4 | 0 | 56.7 | svamp_test_n200_critic_r4k.jsonl | **final: -4.0 vs PoT (paper +0.3). The drop is probably real** |
| 2026-12-06 | M1 | SVAMP | E3 no tool | 200 | 43.0, 40.0, 40.5, 40.0, 40.0 | **40.0** | **47.5** | 12 | 6 | 0.24 | 14.0 | 69.2 | 0 | 54.0 | svamp_test_n200_critic_no-tool_r4k.jsonl | final: -3.0 vs PoT |
| 2026-12-06 | M1 | TabMWP | E4 CRITIC | 200 | 27.0, 28.0, 30.5, 31.5, 33.5 | **33.5** | **45.0** | 16 | 29 | 0.07 | 29.6 | 81.8 | 0 | 74.3 | tabmwp_test_n200_critic_r4k.jsonl | **final: +6.5 over PoT (paper +4.7)** |
| 2026-12-06 | M1 | TabMWP | E3 no tool | 200 | 27.0, 28.0, 30.0, 33.5, 33.0 | **33.0** | **46.0** | 13 | 25 | 0.07 | 24.1 | 79.4 | 0 | 72.6 | tabmwp_test_n200_critic_no-tool_r4k.jsonl | final: +6.0 over PoT |

Run times on Kaggle (both GPUs at once): GSM8K 6.8 h, SVAMP 3.0 h, TabMWP 3.8 h. Average tokens per question: GSM8K about 26,000-28,500, SVAMP about 15,000-15,600, TabMWP about 20,000-21,000.

### What we learned in Phase 4

1. **CRITIC's effect depends on the dataset, and so does the paper's.** In the paper, CRITIC helps TabMWP the most (+4.7), GSM8K a little (+2.0) and SVAMP almost not at all (+0.3). We see the same order: TabMWP +6.5, GSM8K +1.5, SVAMP -4.0. Our TabMWP and GSM8K gains are close to the paper's. SVAMP is the one that went the other way.
2. **The best-case score (CRITIC\*) also follows the paper.** CRITIC* is the score if we could always stop at the first right answer. It rose by +5.5 (GSM8K, paper +5.6), +3.5 (SVAMP, paper +6.3) and +18.0 (TabMWP, paper +19.0). So the model does write right answers during the corrections: on GSM8K and TabMWP almost as much as in the paper, on SVAMP about half as much.
3. **CRITIC breaks many correct answers on every dataset.** Regression was 15% on GSM8K, 12-14% on SVAMP and 24-30% on TabMWP. This is the problem our project is about.
4. **SVAMP is where breaking hurts most.** SVAMP starts with many right answers (86 of 200) and the questions are short and simple, so there is a lot to break and little to fix. CRITIC broke 10 right answers and fixed only 2. This drop is the only Phase 4 change clear enough to be unlikely to be chance (p = 0.04). TabMWP is the opposite: it starts with many wrong answers (146 of 200), often programs that crash or misread the table, so there is a lot to fix (29 fixed, 16 broken).
5. **The gap between CRITIC and CRITIC\* is the room our gate can win back.** CRITIC* is 4 points above CRITIC on GSM8K, 7.5 on SVAMP and 11.5 on TabMWP. In those questions a right answer appeared in some round, but CRITIC did not keep it. A better "keep or change" decision can recover part of this.
6. **The tool barely helps this 7B model.** With and without the execution result, CRITIC ends within 1 point on every dataset (GSM8K 18.0 vs 17.0, SVAMP 39.0 vs 40.0, TabMWP 33.5 vs 33.0). That is well inside chance. The paper has no "without tool" number for LLaMA-2 (only for GPT-3 and ChatGPT in Table 2, where removing the tool makes CRITIC worse), so we cannot compare directly.
7. **Which examples the model sees matters a lot.** In our first GSM8K run (`_r4`), the prompt cutting removed the only example where the program is correct and is kept. The model then rewrote code in 91% of rounds, broke 24% of right answers and ended below PoT (14.0). With that example kept (`_r4k`): code changed in 64% of rounds, 15% broken, CRITIC above PoT (18.0).
8. **Most of CRITIC's effect happens early on GSM8K.** For 140 of 200 GSM8K questions (E4) the answer is the same in rounds 0, 1 and 2, so the stop rule freezes it there. 18 stop at round 3, 23 at round 4, and 19 never repeat three times (their round 4 answer counts). On TabMWP, E4 accuracy kept rising until round 4 (27.0, 28.0, 30.5, 31.5, 33.5), so more rounds help there.
9. **New programs often fail to give an answer, most of all on TabMWP.** Share of empty answers per round (round 0 = PoT, then rounds 1-4), E4: GSM8K 5 / 11.5 / 11 / 13 / 11.5%; SVAMP 0 / 2.5 / 2.5 / 1 / 2%; TabMWP 21.5 / 37.5 / 31.5 / 34 / 34%. E3 is similar. Almost all failures are NameError (GSM8K E4 76 of 85, SVAMP E4 all 15, TabMWP E4 169 of 240 crashes, plus 34 programs that ran but never set `answer`): when the model rewrites a program it renames or forgets variables. An empty answer does not lower the CRITIC score (the previous answer is kept), but the round is wasted, and on TabMWP about a third of all rounds are wasted this way.
10. **Critiques and programs stop where they should (all datasets).** 0 of 800 critiques contain "Here's" and 0 of 800 new programs contain a closing code fence, in all six files. GSM8K critiques are about 600 characters long (90% under 1,000).
11. **Cost.** On a T4 in 4-bit, CRITIC takes about 1-2 minutes and 15,000-28,000 tokens per question (8 model calls with long prompts). GSM8K is the slowest because its prompt is the longest.
12. **13% of TabMWP PoT programs ran but never gave an answer.** The 21.5% empty answers at round 0 are 17 programs that crashed (the 8.5% from Phase 3) plus 26 that ran fine but never set `answer`. These programs simply stop early (for example `start_time = 9`, `end_time = 1`, then nothing). The most likely cause is the PoT stop rule, which ends the program at the first blank line (same as the official code); LLaMA-2 often leaves a blank line inside a program. This probably explains part of our 9-point TabMWP PoT gap. Not fixed, because the official code uses the same stop rule.
13. **The model's critiques are not a reliable judge.** Reading records: a SVAMP critique called "-31 cards" a "reasonable result", and a TabMWP critique said "There is no problem with the above code" before the model rewrote it anyway. SVAMP critiques say the code is correct in 550 of 800 rounds. When a critique says "correct" but the answer still changes, the change breaks and fixes about equally often (SVAMP E4: 7 and 7; all six files: 16 and 17). So for Phase 5, the words of the critique are not a useful keep-or-change signal; the gate should use the model's answer probabilities (Appendix D.1) instead.

## Phase 5: CRITIC with the confidence gate (E5)

### How the gate works

After each CRITIC round, the gate decides whether to keep the new program or the previous one:
1. the new program crashed or gave no answer -> keep the old one;
2. the old program had crashed -> keep the new one;
3. same answer -> keep the new one (nothing changes);
4. otherwise keep the new program only if confidence(new) - confidence(old) >= margin.

The confidence is Member 2's estimator: the model rates the program and its output as (A) absolutely correct ... (D) absolutely wrong, and the four probabilities are turned into a score from 0 to 1.

### Phase 5 run log

| Date | Notebook | What | Result |
| --- | --- | --- | --- |
| 2026-12-11/12 | `04_phase5_tune_gate` | PoT + plain CRITIC on 200 dev questions per dataset, confidence of every program, gate replayed for 8 margins | margin 0.1 best (dev 16.5 / 44.0 / 40.5), Table D |
| 2026-12-13 | `05_phase5_estimators` | second estimator (yes/no) on the same dev files | no better (mean AUROC 0.622 vs 0.619), kept options + 0.1 |
| 2026-12-13/14 | `06_phase5_gated_test` | real gated CRITIC on the 200 test questions | 18.5 / 44.0 / 31.5, 0 answers broken, Table E |

The margin and the estimator were chosen on dev questions only, and the test run was done once.

### What we learned in Phase 5

1. **The gate does what it was built for: no right answer was broken on test.** Plain CRITIC broke 5 (GSM8K), 10 (SVAMP) and 16 (TabMWP) right answers; the gated run broke 0 on each. Regression fell from 12-30% to 0%.
2. **That turns SVAMP around.** CRITIC lost 4 points on SVAMP (43.0 -> 39.0); with the gate it gains 1 (44.0). Gated vs plain CRITIC: 11 questions won, 1 lost, p = 0.006, the clearest result of the project.
3. **GSM8K: a small, unclear gain** (18.0 -> 18.5, 8 won and 7 lost).
4. **TabMWP: the gate blocks good fixes too** (33.5 -> 31.5, 20 won and 24 lost, within chance). The gate fixed 9 wrong answers where plain CRITIC fixed 29. On TabMWP the confidence accepted right proposals (5 of 42, 12%) less often than wrong ones (23 of 142, 16%), so it is no better than chance there.
5. **The confidence score is weak.** On dev it ranks a right program above a wrong one only 59-65% of the time (AUROC 0.587-0.648). With margin 0.1 the gate keeps only a few changes, so most of its effect comes from blocking changes. A simple "keep only crash fixes" rule, which uses no confidence, comes close: on test (replayed on E4) it gives 16.5 / 43.0 / 32.0, against the gate's 18.5 / 44.0 / 31.5.
6. **One margin for all datasets.** Choosing a margin per dataset fitted noise in 200 dev questions (GSM8K's best margin changed between random halves of dev), so I used 0.1 everywhere.
7. **A yes/no confidence prompt did not help.** Same mean AUROC (0.622 vs 0.619) and the same mean dev accuracy, so I kept Member 2's A/B/C/D prompt.
8. **Dev predicted the test pattern for GSM8K and SVAMP** (small gain, big SVAMP fix) **but not for TabMWP**, where plain CRITIC gained much more on test (+6.5) than on dev (+3.0), so blocking cost more on test.
9. **The gate costs almost nothing.** The confidence is one forward pass per decision; tokens and time per question stayed within a few percent of E4 (GSM8K 120.5 vs 124.7 s, SVAMP 52.8 vs 56.7 s, TabMWP 77.5 vs 74.3 s).
10. **The main claims do not depend on how answers are scored.** The official CRITIC scoring (`finqa_equal`, which we copied unchanged) also accepts the gold answer divided or multiplied by 100, with rounding. So a wrong answer can count as right: for example, an answer of 0 counts as right when the gold answer is 4 (`gsm8k_628`). To check that our conclusions do not rest on this, `scripts/make_phase5_figures.py` scores E4 and E5 again with exact matching (same stop rule):

    | Dataset | E4 official -> strict | E5 official -> strict | Broken E4 / E5 (strict) |
    | --- | --- | --- | --- |
    | GSM8K | 18.0 -> 17.5 | 18.5 -> 17.0 | 4 / 0 |
    | SVAMP | 39.0 -> 38.0 | 44.0 -> 43.5 | 11 / 0 |
    | TabMWP | 33.5 -> 30.0 | 31.5 -> 30.0 | 15 / 0 |

    With exact matching the gate still breaks no right answers, and SVAMP still gains (+5.5 points). GSM8K (-0.5) and TabMWP (0.0) become ties, so part of the TabMWP loss in the official numbers comes from the scoring. We keep the official scoring for our main numbers, because the paper uses it, and report this as a robustness check.

What I would do next: a confidence signal that works on table questions (for example, checking the answer against the table, or comparing the old and new program side by side), so the gate can keep TabMWP's good fixes and still block bad ones.

## Figures for the report

Made from the results files with:

```bash
python -m scripts.make_figures --results "G:/My Drive/critic_results" --out results/figures
```

Figure 2 draws a panel for every dataset whose `_r4k` files are in the results folder.

- `results/figures/fig1_phase3_baselines.png`: Vanilla and PoT, ours vs the paper, all three datasets.
- `results/figures/fig2_critic_by_round.png`: accuracy after each CRITIC round (CRITIC and CRITIC*, E4 and E3), one panel per dataset, with the paper's PoT start and its CRITIC / CRITIC* end points. Updated 2026-12-07 with all three datasets.
- `results/figures/fig3_prompt_example_effect.png`: GSM8K E4, first run (`_r4`) vs final run (`_r4k`).

Phase 5 figures are made from the files in the repo (no Google Drive needed) with:

```bash
python -m scripts.make_phase5_figures
```

- `results/figures/fig4_fixed_vs_broken.png`: fixed and broken answers, E4 vs E5, per dataset. E5 breaks none.
- `results/figures/fig5_dev_margin_sweep.png`: dev accuracy and regression for every margin; regression reaches 0 at the chosen 0.1.
- `results/figures/fig6_confidence_right_vs_wrong.png`: confidence of right and wrong programs on dev; the two overlap a lot (AUROC 0.59-0.65).
- `results/tables/phase5_examples.md`: questions the gate saved and good fixes it blocked, with confidence values (for the error analysis).

In the report the figures are renumbered by order of appearance: margin sweep = Fig. 2, accuracy by round = Fig. 3, fixed vs broken = Fig. 4, confidence = Fig. 5 (Fig. 1 is the gate diagram).

## Summary against the paper (LLaMA-2-7B, Table 9)

| Method | GSM8K ours / paper | SVAMP ours / paper | TabMWP ours / paper |
| --- | --- | --- | --- |
| Vanilla | 3.0 / 6.5 | 42.5 / 40.7 | 27.0 / 21.2 |
| PoT | 16.5 / 18.7 | 43.0 / 45.0 | 27.0 / 36.3 |
| CRITIC without the tool | 17.0 / no paper number | 40.0 / no paper number | 33.0 / no paper number |
| CRITIC | 18.0 / 20.7 | 39.0 / 45.3 | 33.5 / 41.0 |
| CRITIC* (best case) | 22.0 / 24.3 | 46.5 / 51.3 | 45.0 / 55.3 |
| CRITIC gain over PoT | +1.5 / +2.0 | -4.0 / +0.3 | +6.5 / +4.7 |
| CRITIC* gain over PoT | +5.5 / +5.6 | +3.5 / +6.3 | +18.0 / +19.0 |
| CRITIC + confidence gate (ours, E5) | 18.5 / not in paper | 44.0 / not in paper | 31.5 / not in paper |

What reproduces, within chance: Vanilla on all three datasets; PoT on GSM8K and SVAMP; the size of the CRITIC and CRITIC* gains on GSM8K and TabMWP; the order of the gains across datasets.

What does not: PoT on TabMWP (27.0 vs 36.3, see Phase 3 point 4), which pulls TabMWP's CRITIC score down with it; and CRITIC on SVAMP, which lost 4 points where the paper gained 0.3.

## Phase 4 checklist (Step 4.3 of the starter guide)

Tick each box when done.

| Check | GSM8K E4 | GSM8K E3 | SVAMP E4 | SVAMP E3 | TabMWP E4 | TabMWP E3 |
| --- | --- | --- | --- | --- | --- | --- |
| 200 rows, 5 answers each (round 0 = PoT) | [x] 200 rows, 200 unique ids; 5 `pred`/`code`/`report`, 4 `critiques` each | [x] same | [x] same | [x] same | [x] same | [x] same |
| Round 0 accuracy = Phase 3 PoT accuracy | [x] 16.5 | [x] 16.5 | [x] 43.0 | [x] 43.0 | [x] 27.0 | [x] 27.0 |
| Read 5 records by eye: the critique ends before "Here's a better solution", the program ends before the closing backticks | [x] (also checked by script: 0 of 800 problems) | [x] same | [x] (script: 0 of 800) | [x] same | [x] same | [x] same |
| No "longest prompt" warnings; no correct-program example left out (GSM8K 1; SVAMP 2, 4) | [x] only ex. 4 left out | [x] only ex. 4 | [x] nothing left out | [x] nothing left out | [x] nothing left out | [x] nothing left out |
| E4 at or above PoT, and E3 not above E4 (same direction as the paper) | [x] 18.0 >= 16.5; 17.0 <= 18.0 | | [ ] no: 39.0 < 43.0, and E3 40.0 > E4 39.0 (a finding, see point 4) | | [x] 33.5 >= 27.0; 33.0 <= 33.5 | |
| Crash rate of new programs (empty answers per round) | [x] rounds 1-4: 11.5 / 11.0 / 13.0 / 11.5% (PoT: 5% empty) | [x] 14.0 / 14.0 / 12.0 / 14.5% | [x] 2.5 / 2.5 / 1.0 / 2.0% (PoT 0%) | [x] 2.0 / 2.5 / 1.0 / 4.0% | [x] 37.5 / 31.5 / 34.0 / 34.0% (PoT 21.5%) | [x] 37.0 / 39.5 / 31.5 / 31.0% |
| Logged here and in `results/tables/README.md` | [x] run log; README Tables A, C (E4) and per-round table | [x] run log; README Tables A, C (E3) and per-round table | [x] same as GSM8K E4 | [x] same as GSM8K E3 | [x] same as GSM8K E4 | [x] same as GSM8K E3 |

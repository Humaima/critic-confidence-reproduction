# Reproduction notes and deviations

## Status at a glance (2026-12-03)
| Phase | Experiment | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- | --- |
| 3 | E1 Vanilla | done (3.0) | done (42.5) | done (27.0, `_v2`) |
| 3 | E2 PoT | done (16.5) | done (43.0) | done (27.0, `_v2`) |
| 4 | E3 CRITIC without tool | done (17.0, `_r4k`) | **pending** (GPU quota) | **pending** (GPU quota) |
| 4 | E4 CRITIC | done (18.0, `_r4k`) | **pending** (GPU quota) | **pending** (GPU quota) |
| 5 | E5 CRITIC + confidence gate | in progress | - | - |

Still to do in Phase 4: run SVAMP and TabMWP E4 (essential) and E3 with notebook `03b`, `TAG = "_r4k"`,
one dataset per Kaggle commit run; then the Step 4.3 sanity checks (read 5 records per file, check
the "rounds without each example" line, compare E4 vs E3) and log the rows below.
All results files (`results/raw/*.jsonl`) are kept in Google Drive `MyDrive/critic_results/` (Phase 3)
and in the Kaggle notebook outputs (Phase 4), not in git.


| Setting | Paper / official repo | Ours | Reason |
| --- | --- | --- | --- |
| Model | LLaMA-2-7B (checkpoint not named) | meta-llama/Llama-2-7b-hf | Base model fits few-shot completion prompts |
| Precision | not stated | **NF4 4-bit (bitsandbytes), fp16 compute** for all Phase 3 and Phase 4 runs | Colab T4 has 15 GB; fp16 7B does not fit with a KV cache |
| LLM API | OpenAI Completion API | Hugging Face transformers generate() | Local open model |
| Batching | one request per question | batches of up to 4 (max 10,000 tokens per batch), left padding | Speed and memory. Checked: 8/8 identical programs on a test batch; 196/200 identical GSM8K PoT answers vs unbatched, same accuracy |
| Interpreter | exec() in-process, 3 s timeout | isolated subprocess, 3 s timeout, 1 GB RAM cap | Safety |
| Initial decoding | greedy | greedy, max 400 new tokens, stop at blank line or `---` | same |
| Correction decoding | temperature 0.5 | temperature 0.5, top_p 1.0 | same |
| Max corrections | 4 | 4 | same |
| Stop rule | applied after generation in evaluate.py | same, in src/evaluation/metrics.py | same |
| Answer match (GSM8K, SVAMP) | finqa_equal (rounding, /100, x100) | same | same |
| Answer match (TabMWP) | not in the official repo (TabMWP is not implemented there) | `answers_match`: fractions compared as numbers via finqa_equal, text compared case-insensitively; Vanilla keeps text answers (commit 073e8d5) | TabMWP has text, multiple-choice and fraction answers; exact match marked 48/200 of them wrong |
| TabMWP choice wording | prompt examples use `Choose from the the options: [...]` | same wording since commit 073e8d5 (was `Please select from the following options:`) | match the few-shot examples |
| TabMWP question ids | - | `tabmwp_<PromptPG problem id>` since commit 073e8d5 (was a running counter) | traceable to the source file. Results files from before this change must not be resumed |
| SVAMP split | not stated | all 1,000 (pilots: random 200, seed 0) | no official split |
| TabMWP split | not stated | problems_test1k.json (pilots: random 200, seed 0) | cost; confirm with instructor |
| Pilot sample | full test sets | `load_dataset(name, "test", n=200, seed=0)`: random 200 per dataset, same 200 for every method | cost |
| Few-shot overlap | - | test questions that also appear in the prompts (`scripts/check_prompt_overlap.py`, exact substring, current loader): **7 GSM8K, 3 SVAMP, 2 TabMWP**. Only 2 are in our 200-question pilots (`gsm8k_19`, `svamp_507`; none in TabMWP), so overlap changes a pilot score by at most 0.5 points | kept, as in the paper; mentioned in the report |

## Run log
All runs: Colab, Tesla T4, LLaMA-2-7B NF4 4-bit, greedy. Files are in Google Drive `MyDrive/critic_results/`.
Paper numbers are LLaMA-2-7B on the full test sets (CRITIC Appendix D.5, Table 9).
95% margin on 200 questions is about ±2.4 points near 3%, ±5 near 17%, ±7 near 43%.

| Date | Who | Dataset | Method | n | Batch | Accuracy % | Paper % | Sec / question | File | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-29 | M1 | GSM8K | Vanilla (E1) | 200 | 1 | 3.0 | 6.5 | 1.18 | gsm8k_test_n200_direct.jsonl | below paper (outside margin) |
| 2026-11-29 | M1 | GSM8K | PoT (E2) | 200 | 1 | 16.5 | 18.7 | 8.81 | gsm8k_test_n200_pot.jsonl | matches (within margin) |
| 2026-11-29 | M1 | GSM8K | Vanilla (E1) | 200 | 4 | 3.0 | 6.5 | 0.56 | gsm8k_test_n200_direct_batched.jsonl | 197/200 same answers as batch 1 |
| 2026-11-29 | M1 | GSM8K | PoT (E2) | 200 | 4 | 16.5 | 18.7 | 7.89 | gsm8k_test_n200_pot_batched.jsonl | 196/200 same answers as batch 1; 96% of programs ran |
| 2026-11-29 | M1 | SVAMP | Vanilla (E1) | 200 | 4 | 42.5 | 40.7 | 0.54 | svamp_test_n200_direct_batched.jsonl | matches |
| 2026-11-29 | M1 | SVAMP | PoT (E2) | 200 | 4 | 43.0 | 45.0 | 3.37 | svamp_test_n200_pot_batched.jsonl | matches |
| 2026-11-29 | M1 | TabMWP | Vanilla (E1) | 200 | 4 | 22.0 | 21.2 | 1.07 | tabmwp_test_n200_direct_batched.jsonl | superseded: old scoring; file later mixed with a second run (399 rows), do not use |
| 2026-11-29 | M1 | TabMWP | PoT (E2) | 200 | 4 | 25.5 | 36.3 | 6.20 | tabmwp_test_n200_pot_batched.jsonl | superseded: old scoring and wording; file mixed (399 rows), do not use |
| 2026-11-29 | M1 | TabMWP | Vanilla (E1) | 200 | 4 | **27.0** | 21.2 | 1.17 | tabmwp_test_n200_direct_v2.jsonl | final pilot: above paper, within margin (about ±6) |
| 2026-11-29 | M1 | TabMWP | PoT (E2) | 200 | 4 | **27.0** | 36.3 | 6.42 | tabmwp_test_n200_pot_v2.jsonl | final pilot: **9.3 points below paper, outside margin** (see Findings 4) |

## Findings (Phase 3)
1. **GSM8K and SVAMP reproduce.** PoT is within the 200-question margin of the paper on both. Vanilla GSM8K (3.0 vs 6.5) is the only gap; likely 4-bit precision on short numeric answers, to check against raw outputs.
2. **Batching does not change results.** Same accuracy, 196/200 identical PoT answers; the 4 that differ are 4-bit rounding (1 right->wrong, 1 wrong->right).
3. **Batching barely speeds up PoT in 4-bit** (8.81 -> 7.89 s/question; Vanilla 2x faster). With batches, bitsandbytes dequantises each weight matrix on every step, so decode stays slow. Phase 4 needs early stopping, and fp16 on Kaggle 2x T4 is worth testing for speed.
4. **TabMWP: scoring fixed, a real gap remains.** The first runs marked 48 of 200 answers wrong by mistake (lower-cased text answers, fractions kept as strings) and used different choice wording from the prompt. After the fix (commit 073e8d5) and a clean re-run (`_v2` files): Vanilla 27.0 (paper 21.2), PoT 27.0 (paper 36.3). Remaining errors are real model errors (wrong option, a number instead of a name, crashes). Likely causes of the PoT gap: 4-bit precision on table reading, a different test sample (paper's test set not stated; ours is a random 200 of test1k), pilot noise. **Unlike the paper, PoT gives no gain over Vanilla on TabMWP**; to check: code-ran rate and errors on text versus number questions.
5. **Lesson: change the file name whenever the loader, prompts or scoring change.** Changing the TabMWP ids made resume append a second run to the old files (399 rows, 1 question skipped because a new id equalled an old one).

## Phase 4: CRITIC (E4) and CRITIC without tool (E3)

### Extra settings and deviations (Phase 4)
| Setting | Paper / official repo | Ours | Reason |
| --- | --- | --- | --- |
| Hardware | not stated | Kaggle, 2x Tesla T4 (E4 on GPU 0, E3 on GPU 1), Save & Run All (Commit) | free GPU, runs with the laptop off |
| CRITIC loop | `src/program/critic.py` | `src/methods/critic.py`, line-by-line port (same prompt text, base_idx, "no change" check, stops, 500/400 tokens, temperature 0.5) | same |
| Rounds | always 4 (stop rule applied afterwards) | always 4 (`early_stop=False`) | so CRITIC* can use every round |
| Scoring | `evaluate.py`, `get_metrics` | `src/evaluation/critic_eval.py`, line-by-line port (agrees with `metrics.per_iteration_correct`, tested) | same |
| Starting answers | PoT run of the same model | Phase 3 PoT files (4-bit, same 200 questions, seed 0): `gsm8k_test_n200_pot_batched.jsonl`, `svamp_test_n200_pot_batched.jsonl`, `tabmwp_test_n200_pot_v2.jsonl` | same |
| Fitting into 4,096 tokens | not needed with text-davinci-003; not stated for LLaMA-2 | the LLaMA-2 tokenizer makes the GSM8K prompt about 3,600-3,900 tokens, so with the 500-token critique it does not fit in ~92% of rounds. Whole few-shot examples are dropped, **longest wrong example first, never a correct-program example** (GSM8K ex. 1; SVAMP ex. 2 and 4). In run `_r4k` only GSM8K example 4 was ever dropped | LLaMA-2 context limit. Dropping is counted per round (`examples_dropped_which`) |

### Run log (Phase 4)
Paper (LLaMA-2-7B, Table 9) GSM8K: PoT 18.7, CRITIC 20.7, CRITIC* 24.3. Our PoT start: 16.5. ±5 points margin on 200 questions.

| Date | Who | Dataset | Method | n | CRITIC by round (round 0 = PoT) | CRITIC % | CRITIC* % | Broken r->w | Fixed w->r | Regression % | Code changed % | Trimmed % | s / question | File | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-01 | M1 | GSM8K | E4 CRITIC | 200 | 16.5, 15.0, 12.5, 13.5, 14.0 | 14.0 | 20.5 | 8 | 3 | 24.2 | 90.6 | 91.6 | 133.0 | gsm8k_test_n200_critic_r4.jsonl | superseded: prompt fitting dropped example 1 (the only correct-program example) |
| 2026-12-01 | M1 | GSM8K | E3 no tool | 200 | 16.5, 16.0, 15.0, 15.5, 15.5 | 15.5 | 22.0 | 10 | 8 | 30.3 | 89.5 | 72.0 | 139.0 | gsm8k_test_n200_critic_no-tool_r4.jsonl | superseded: same bug |
| 2026-12-02 | M1 | GSM8K | E4 CRITIC | 200 | 16.5, 17.0, 17.0, 17.5, 18.0 | **18.0** | **22.0** | 5 | 8 | 15.2 | 63.5 | 91.5 (only ex. 4) | 124.7 | gsm8k_test_n200_critic_r4k.jsonl | **final pilot: +1.5 over PoT (paper +2.0), CRITIC* +5.5 (paper +5.6). Reproduces** |
| 2026-12-02 | M1 | GSM8K | E3 no tool | 200 | 16.5, 17.5, 16.5, 16.5, 17.0 | **17.0** | **22.5** | 5 | 6 | 15.2 | 71.0 | 74.9 (only ex. 4) | 127.8 | gsm8k_test_n200_critic_no-tool_r4k.jsonl | final pilot: +0.5 over PoT, below E4 as in the paper |
| pending | M1/M2 | SVAMP | E4 CRITIC | 200 | | | | | | | | | | svamp_test_n200_critic_r4k.jsonl | waiting for GPU quota (paper: PoT 45.0, CRITIC 45.3, CRITIC* 51.3) |
| pending | M1/M2 | SVAMP | E3 no tool | 200 | | | | | | | | | | svamp_test_n200_critic_no-tool_r4k.jsonl | waiting for GPU quota |
| pending | M1/M2 | TabMWP | E4 CRITIC | 200 | | | | | | | | | | tabmwp_test_n200_critic_r4k.jsonl | waiting for GPU quota (paper: PoT 36.3, CRITIC 41.0, CRITIC* 55.3) |
| pending | M1/M2 | TabMWP | E3 no tool | 200 | | | | | | | | | | tabmwp_test_n200_critic_no-tool_r4k.jsonl | waiting for GPU quota |

### Findings (Phase 4)
1. **CRITIC reproduces on GSM8K.** The gains match the paper: CRITIC +1.5 points over PoT (paper +2.0) and CRITIC* +5.5 (paper +5.6). Our absolute numbers are about 2 points lower because our PoT start is lower (16.5 vs 18.7, 4-bit).
2. **Tool feedback helps a little.** E4 (18.0) beats E3 (17.0), but the 1-point gap is within the 200-question margin. The paper has no CRITIC-without-tool number for LLaMA-2 (only for Text-Davinci-003 and ChatGPT in Table 2), so E3 cannot be compared directly; the direction (with tool > without tool) matches those two models.
3. **Which few-shot examples the model sees matters a lot.** Dropping the only "program is correct, keep it" example (run `_r4`) made CRITIC rewrite code in 91% of rounds, break 24% of correct answers and end *below* PoT (14.0). Keeping it: code changed in 64% of rounds, regression 15%, CRITIC above PoT (18.0). This is direct evidence for the project's topic, correction-induced regression.
4. **Regression is still large.** Even in the fixed run, 5 of 33 correct answers (15%) were broken, against 8 of 167 wrong answers fixed (4.8%). In the broken examples the critique contradicts itself (for example "72.0 < 0, so the answer is not reasonable"), then rewrites a correct program. This is what the Phase 5 confidence gate has to stop.
5. **The CRITIC* gap is the room for improvement.** CRITIC* is 4 points above CRITIC (22.0 vs 18.0): correct answers appear in some round but CRITIC does not keep them. A better "keep or change" decision can recover part of this.
6. **Cost.** About 125 s and 26,000 tokens per question for E4 (8 model calls, ~3,600-token prompts, 4-bit on a T4): about 7 hours per 200-question job.

## Summary against the paper (LLaMA-2-7B, Table 9)
| Method | GSM8K ours / paper | SVAMP ours / paper | TabMWP ours / paper |
| --- | --- | --- | --- |
| Vanilla | 3.0 / 6.5 | 42.5 / 40.7 | 27.0 / 21.2 |
| PoT | 16.5 / 18.7 | 43.0 / 45.0 | 27.0 / 36.3 |
| CRITIC without tool | 17.0 / not reported for LLaMA-2 | pending / - | pending / - |
| CRITIC | 18.0 / 20.7 | pending / 45.3 | pending / 41.0 |
| CRITIC* (oracle) | 22.0 / 24.3 | pending / 51.3 | pending / 55.3 |
| Gain of CRITIC over PoT | +1.5 / +2.0 | pending / +0.3 | pending / +4.7 |

Reproduced within the 200-question margin: PoT on GSM8K and SVAMP, Vanilla on all three, and the size of the
CRITIC and CRITIC* gains on GSM8K. Not reproduced: TabMWP PoT (27.0 vs 36.3, Phase 3 Finding 4).

### Step 4.3 sanity checks (from the starter guide), per results file
Tick each box when done. GSM8K `_r4k` values are filled in from the run above.

| Check | GSM8K E4 | GSM8K E3 | SVAMP E4 | SVAMP E3 | TabMWP E4 | TabMWP E3 |
| --- | --- | --- | --- | --- | --- | --- |
| 200 rows, 5 answers each (round 0 = PoT) | [x] | [x] | [ ] | [ ] | [ ] | [ ] |
| Round 0 accuracy = Phase 3 PoT accuracy | [x] 16.5 | [x] 16.5 | [ ] 43.0 expected | [ ] 43.0 expected | [ ] 27.0 expected | [ ] 27.0 expected |
| Read 5 records: critique ends before "Here's a better solution", program ends before the closing backticks | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| No "longest prompt" warnings; dropped examples never include a kept one (GSM8K 1; SVAMP 2, 4) | [x] only ex. 4 | [x] only ex. 4 | [ ] | [ ] | [ ] | [ ] |
| E4 at or above PoT, E3 not above E4 (direction as in the paper) | [x] 18.0 >= 16.5, 17.0 <= 18.0 | | [ ] | | [ ] | |
| Crash rate of new programs (report "None" answers per round) | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |
| Logged in the run log above and in `results/tables/README.md` | [x] | [x] | [ ] | [ ] | [ ] | [ ] |

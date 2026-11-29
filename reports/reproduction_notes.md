# Reproduction notes and deviations

| Setting | Paper / official repo | Ours | Reason |
| --- | --- | --- | --- |
| Model | LLaMA-2-7B (checkpoint not named) | meta-llama/Llama-2-7b-hf | Base model fits few-shot completion prompts |
| Precision | not stated | **NF4 4-bit (bitsandbytes), fp16 compute** for all Phase 3 runs | Colab T4 has 15 GB; fp16 7B does not fit with a KV cache |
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
| Few-shot overlap | - | test questions that also appear in the prompts: see `scripts/check_prompt_overlap.py` (Member 2's latest count) | report with and without |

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

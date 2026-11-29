## What
Phase 3 (E1 Vanilla, E2 PoT) plus fixes found while running the pilots.
This also brings dev up to date with main (PRs #4 and #5 were merged into main, not dev).

## Changes to Member 2's files, please review
- `src/evaluation/answer_parser.py`: new `answers_match(pred, gt, dataset)`.
  GSM8K/SVAMP unchanged (finqa_equal). TabMWP: fractions compared as numbers ("22/81"),
  text compared case-insensitively ("Clarinet" vs "clarinet").
- `src/evaluation/metrics.py`: `per_iteration_correct` uses `answers_match`
  (dataset read from the id prefix, e.g. `tabmwp_...`).
- `src/data/dataset_loader.py`:
  - TabMWP options now use the prompt's own wording: "Choose from the the options:"
  - TabMWP ids use the PromptPG problem id (`tabmwp_<pid>`)
  - files opened as UTF-8 (fixes "Â°C" on Windows); downloads written to a .part file first

## My changes
- `src/models/generation.py`: batched generation, max 10,000 tokens per batch, safe out-of-memory retry
- `src/models/model_loader.py`: left padding, pad token, no max_length warning
- `src/methods/baselines.py`: batching, resume after a disconnect, `answers_match`
- `tests/test_phase3.py`: interpreter, prompts, batching, resume (15 tests pass)
- `reports/reproduction_notes.md`: Phase 3 run log and findings

## Results (200 questions, T4, 4-bit)
| | GSM8K | SVAMP | TabMWP |
|---|---|---|---|
| PoT (ours) | 16.5 | 43.0 | 25.5 (re-run with fixed scoring pending) |
| PoT (paper) | 18.7 | 45.0 | 36.3 |

## Still open for Member 2 (before Phase 5)
- `acceptance_rate` in metrics.py currently equals final accuracy
- SVAMP dev questions overlap with test
- latency key: baselines write `latency_s`

## How to test
python -m pytest tests -q   # 15 passed

# Data

The datasets are not stored in git. Download them into `data/raw/` with:

```bash
python -m src.data.dataset_loader --download
```

| Dataset | Where it comes from | Test questions | Dev questions (for tuning in Phase 5) |
| --- | --- | --- | --- |
| GSM8K | [openai/grade-school-math](https://github.com/openai/grade-school-math) | 1,319 | 300 (the first 300 of the train set) |
| SVAMP | [arkilpatel/SVAMP](https://github.com/arkilpatel/SVAMP), `SVAMP.json` | 1,000 (all of it; there is no official test split) | 200 (the first 200 questions of the file that are **not** in our 200-question test pilot) |
| TabMWP | [lupantech/PromptPG](https://github.com/lupantech/PromptPG), `data/tabmwp/` | 1,000 (`problems_test1k.json`) | 1,000 (`problems_dev1k.json`) |

Our pilots use a random 200 of the test questions: `load_dataset(name, "test", n=200, seed=0)`. Every method gets the same 200.

Every question, from any dataset, comes back in the same format:

```json
{"id": "gsm8k_0", "question": "...", "gt": 42.0, "table": null, "table_title": null}
```

- `id`: `gsm8k_<row>`, `svamp_<row>`, or `tabmwp_<PromptPG problem id>`.
- `gt`: the correct answer. A number when it is a number, otherwise lower-case text (TabMWP has text, multiple-choice and fraction answers).
- `table` and `table_title`: only for TabMWP, otherwise `null`.

Two things to watch:

- **Never use test answers to choose settings.** Thresholds for the Phase 5 gate must be picked on the dev questions only.
- **SVAMP dev questions are kept apart from the test pilot (fixed 2026-12-07).** SVAMP has only one file, so dev and test come from the same 1,000 questions. Our first dev set (the first 200 rows) shared 37 questions with the 200-question test pilot. Now dev is the first 200 questions that are *not* in the pilot, and a test (`test_dev_never_overlaps_the_test_pilot`) checks that no dev question, in any dataset, is also in the pilot. The pilot itself did not change, so all Phase 3 and 4 results still match.
- **Ids are only unique within one file.** GSM8K ids are row numbers, so `gsm8k_19` in dev (train file) is a different question from `gsm8k_19` in test. Keep dev and test results in separate files (the file names include the split).

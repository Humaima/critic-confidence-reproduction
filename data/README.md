# Data

The datasets are not stored in git. Download them into `data/raw/` with:

```bash
python -m src.data.dataset_loader --download
```

| Dataset | Where it comes from | Test questions | Dev questions (for tuning in Phase 5) |
| --- | --- | --- | --- |
| GSM8K | [openai/grade-school-math](https://github.com/openai/grade-school-math) | 1,319 | 300 (the first 300 of the train set) |
| SVAMP | [arkilpatel/SVAMP](https://github.com/arkilpatel/SVAMP), `SVAMP.json` | 1,000 (all of it; there is no official test split) | 200 (the first 200 of the same file) |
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
- **SVAMP dev and test overlap.** SVAMP has no separate dev set, so its dev questions are the first 200 rows of the same file the test pilot is drawn from. 37 of the 200 dev questions are also in the 200-question test pilot (checked 2026-12-07; GSM8K has no overlap because its dev questions come from the train set). Before Phase 5, either pick dev questions that are not in the pilot, or say clearly in the report that they overlap.

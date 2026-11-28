# Data sources and splits

| Dataset | Source | Test size | Dev size |
|---|---|---|---|
| GSM8K | openai/grade-school-math (raw GitHub) | 1319 | 300 (first 300 of train) |
| SVAMP | arkilpatel/SVAMP (raw GitHub) | 1000 | 200 (first 200 of same file) |
| TabMWP | lupantech/PromptPG tabmwp (raw GitHub) | 1000 (test1k) | full dev1k |

`load_dataset(name, split="test"|"dev", n=-1, seed=0)` returns:
```json
{"id": "gsm8k_0", "question": "...", "gt": 42.0, "table": null, "table_title": null}
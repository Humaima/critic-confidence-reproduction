# Reproduction notes and deviations

| Setting | Paper / official repo | Ours | Reason |
| --- | --- | --- | --- |
| Model | LLaMA-2-7B (checkpoint not named) | meta-llama/Llama-2-7b-hf | Base model fits few-shot completion prompts |
| Precision | not stated | fp16 (or 4-bit NF4 on T4) | GPU memory |
| LLM API | OpenAI Completion API | Hugging Face transformers generate() | Local open model |
| Interpreter | exec() in-process, 3 s timeout | isolated subprocess, 3 s timeout, 1 GB RAM cap | Safety |
| Initial decoding | greedy | greedy | same |
| Correction decoding | temperature 0.5 | temperature 0.5, top_p 1.0 | same |
| Max corrections | 4 | 4 | same |
| Stop rule | applied after generation in evaluate.py | same, in src/evaluation/metrics.py | same |
| Answer match | finqa_equal (rounding, /100, x100) | same; text answers lower-cased | TabMWP multiple choice |
| SVAMP split | not stated | all 1,000 | no official split |
| TabMWP split | not stated | problems_test1k.json | cost; confirm |
| Few-shot overlap | - | 9 GSM8K, 3 SVAMP, 3 TabMWP test questions also appear in the prompts | report with and without |

## Run log
| Date | Who | Dataset | Method | n | GPU | Accuracy | File |
| --- | --- | --- | --- | --- | --- | --- | --- |

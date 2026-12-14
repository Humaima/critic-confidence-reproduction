# Dev results (Phase 5, step 5.4)

These are the files I used to choose the gate margin. They come from Kaggle notebook `notebooks/04_phase5_tune_gate.ipynb` (run on 2026-12-11/12, LLaMA-2-7B in 4-bit, two T4 GPUs, about 7.5 hours).

The dev questions are 200 per dataset and never overlap with the 200 test questions (see `src/data/dataset_loader.py`).

| File | What is in it |
| --- | --- |
| `<dataset>_dev_n200_pot.jsonl` | PoT answers on the dev questions (the starting point for CRITIC) |
| `<dataset>_dev_n200_critic_r4k_conf.jsonl` | plain CRITIC (E4) on the dev questions, same settings as Phase 4 (`_r4k`), plus `conf`: the model's confidence (A/B/C/D prompt) for the program of every round. `None` means the program crashed or gave no answer |
| `logs/<dataset>_phase5_dev.log` | the full log of each Kaggle job |

I left out the plain `_critic_r4k.jsonl` files because each `_conf` file already holds everything in them, plus the `conf` list.

To get Table D again (CPU only, a few seconds):

```bash
python -m scripts.tune_gate results/dev/gsm8k_dev_n200_critic_r4k_conf.jsonl results/dev/svamp_dev_n200_critic_r4k_conf.jsonl results/dev/tabmwp_dev_n200_critic_r4k_conf.jsonl
```

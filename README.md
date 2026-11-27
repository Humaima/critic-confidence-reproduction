# Confidence-Aware Tool-Interactive Self-Correction

Reproduction of the mathematical program synthesis experiments of
[CRITIC (ICLR 2024)](https://arxiv.org/abs/2305.11738) with LLaMA-2-7B on GSM8K, SVAMP and TabMWP,
plus a confidence-aware correction acceptance gate (CACA) that tries to reduce
correction-induced regression (correct answers that CRITIC turns into wrong ones).

Prompts in `prompts/gsm8k|svamp|tabmwp` are copied unchanged from
[microsoft/ProphetNet/CRITIC](https://github.com/microsoft/ProphetNet/tree/master/CRITIC).

## Setup

```bash
pip install -r requirements.txt
python -m src.data.dataset_loader --download   # datasets -> data/raw/
python -m pytest tests -q                      # runs without a GPU
```

GPU runs: open `notebooks/01_environment_setup.ipynb` in Colab.

## Experiments

| ID | Method | Command |
| --- | --- | --- |
| E1 | Vanilla | `python -m scripts.run_experiment --dataset gsm8k --method direct` |
| E2 | Program-of-Thought | `python -m scripts.run_experiment --dataset gsm8k --method pot` |
| E3 | CRITIC w/o tool | `python -m scripts.run_experiment --dataset gsm8k --method critic_no-tool` |
| E4 | CRITIC | `python -m scripts.run_experiment --dataset gsm8k --method critic` |
| E5 | CRITIC + gate | `python -m scripts.run_experiment --dataset gsm8k --method critic_gate --margin 0.05` |

Add `--n 200` for a pilot, `--load_in_4bit` on a T4, `--split dev` for threshold tuning.
Evaluate any results file: `python -m src.evaluation.metrics results/raw/<file>.jsonl`

## Team

| Member | Owns |
| --- | --- |
| Member 1 | model wrapper, Python tool, baselines, CRITIC loop, gate integration |
| Member 2 | datasets, answer parsing, metrics, confidence estimator, threshold study |

## Results

See `reports/reproduction_notes.md` (deviations, run log) and `results/tables/`.

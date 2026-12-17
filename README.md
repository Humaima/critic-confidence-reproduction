# Confidence-Gated Self-Correction for Math Problems

Can a language model fix its own mistakes without breaking the answers it already got right?

We rebuilt **CRITIC** with LLaMA-2-7B and added a **confidence gate**: a correction is kept only when the model is clearly more sure of it.

A Generative AI course project (MS AI) by **Humaima Anwar** and **Minahil Mehdi**.

## The idea

[CRITIC](https://arxiv.org/abs/2305.11738) (ICLR 2024) lets a model check its own math answers. The model writes a Python program, runs it, looks for mistakes and writes a new one.

The catch: it sometimes turns a **right** answer into a **wrong** one. In our runs, CRITIC broke 12-30% of the answers that were already right.

Our fix is simple. After each correction, the model rates how sure it is of the old and the new answer. The new one is kept only if it scores at least **0.1** higher. We picked 0.1 on separate practice questions, never on the test questions.

## Results

Accuracy in %, on the same 200 test questions per dataset. Paper numbers (LLaMA-2-7B) are in brackets.

| Method | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- |
| PoT: write a Python program | 16.5 (18.7) | 43.0 (45.0) | 27.0 (36.3) |
| CRITIC | 18.0 (20.7) | 39.0 (45.3) | **33.5** (41.0) |
| **CRITIC + our gate** | **18.5** | **44.0** | 31.5 |
| Right answers broken by CRITIC | 5 | 10 | 16 |
| Right answers broken with our gate | **0** | **0** | **0** |

In short:

- The gate stopped CRITIC from breaking right answers, on all three datasets.
- On SVAMP it turned CRITIC's loss into a gain: 39.0% to 44.0% (p = 0.006).
- On GSM8K and TabMWP the change is within chance. On TabMWP the gate also blocked some good fixes.
- The weak spot is the confidence score. It tells right from wrong only a little better than guessing.

![Fixed and broken answers with and without the gate](results/figures/fig4_fixed_vs_broken.png)

All tables are in [`results/tables/README.md`](results/tables/README.md). The full story of every run is in [`reports/reproduction_notes.md`](reports/reproduction_notes.md).

## Quick start

You need Python 3.10+. To run the model you also need an NVIDIA GPU and access to [Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf) on Hugging Face.

```bash
git clone https://github.com/Humaima/critic-confidence-reproduction.git
cd critic-confidence-reproduction
pip install -r requirement.txt
python -m pytest tests -q        # 66 passed, no GPU needed
```

Remake the figures and tables from our saved results (no GPU):

```bash
python -m scripts.make_phase5_figures
```

Run an experiment again (GPU). Swap `gsm8k` for `svamp` or `tabmwp`:

```bash
python -m scripts.run_experiment --dataset gsm8k --method pot --n 200 --load_in_4bit
python -m scripts.run_experiment --dataset gsm8k --method critic_gate --margin 0.1 --pot_file results/raw/gsm8k_test_n200_pot.jsonl --tag _r4k --load_in_4bit
```

Put your Hugging Face token in `HF_TOKEN`. Never commit it.

## What's inside

| Folder | What it has |
| --- | --- |
| `src/` | Data loading, the model, the CRITIC loop, the confidence gate and scoring |
| `scripts/` | One command per experiment, plus scripts for tables and figures |
| `prompts/` | The original CRITIC prompts and our confidence prompts |
| `notebooks/` | The Colab and Kaggle notebooks we ran (`04`-`06` are the gate) |
| `results/` | Saved runs, tables and figures |
| `reports/` | Our notes on every run and on the paper |
| `tests/` | 66 tests that run without a GPU |

## How we differ from the paper

- The model runs in 4-bit to fit on a free 16 GB GPU.
- We use 200 test questions per dataset, not the full sets.
- Long GSM8K prompts don't fit in 4,096 tokens, so we drop one example with a wrong program.

## Team

- **Humaima Anwar:** model and generation, PoT and CRITIC runs, the gate inside CRITIC, picking the margin, final runs and figures.
- **Minahil Mehdi:** datasets, answer checking and metrics, the confidence score and gate rules.

## Credits

CRITIC's method, prompts and scoring code come from [microsoft/ProphetNet](https://github.com/microsoft/ProphetNet/tree/master/CRITIC). Our code is under the MIT licence.

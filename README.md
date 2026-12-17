# Confidence-Gated Self-Correction for Math Problems

Can a language model fix its own mistakes without breaking the answers it already got right? We rebuild CRITIC with LLaMA-2-7B, and then add a "confidence gate" that keeps a correction only when the model is clearly more sure of it.

A two-person project for the Generative AI course (MS AI) by **Humaima Anwar** and **Minahil Mehdi**.

## The idea in short

Language models can be asked to check and fix their own answers. The [CRITIC paper](https://arxiv.org/abs/2305.11738) (ICLR 2024) does this for math: the model writes a Python program, runs it, reads the result, points out what looks wrong, and writes a new program.

The problem is that this sometimes turns a **right** answer into a **wrong** one. When we tried CRITIC ourselves, it broke 12-30% of the answers that were already right.

So we did two things:

1. **Rebuilt CRITIC** with LLaMA-2-7B on three math datasets: GSM8K, SVAMP and TabMWP.
2. **Added a confidence gate.** After each correction, the model rates how sure it is about the old answer and the new one. The new one is kept only if the model is clearly more sure of it (by a margin of 0.1, chosen on separate practice questions).

## What we found

Accuracy in %, on the same 200 test questions per dataset. The numbers in brackets are from the CRITIC paper (LLaMA-2-7B, Appendix D.5, Table 9).

| Method | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- |
| Answer directly (E1) | 3.0 (6.5) | 42.5 (40.7) | 27.0 (21.2) |
| Write a Python program, PoT (E2) | 16.5 (18.7) | 43.0 (45.0) | 27.0 (36.3) |
| CRITIC without running the code (E3) | 17.0 | 40.0 | 33.0 |
| CRITIC (E4) | 18.0 (20.7) | 39.0 (45.3) | **33.5** (41.0) |
| **CRITIC + our confidence gate (E5)** | **18.5** | **44.0** | 31.5 |
| Right answers broken by CRITIC | 5 of 33 | 10 of 86 | 16 of 54 |
| Right answers broken with our gate | **0 of 33** | **0 of 86** | **0 of 54** |

What this means:

- **Our CRITIC behaves like the paper's** on GSM8K and TabMWP: it gains about as much over PoT (+1.5 vs +2.0, and +6.5 vs +4.7). On SVAMP it lost 4 points, where the paper gained 0.3.
- **The gate stopped CRITIC from breaking right answers.** Zero broken answers on all three datasets.
- **On SVAMP, the gate fixed CRITIC's loss**: 39.0% to 44.0%. This difference is real, not luck (sign test p = 0.006).
- **On GSM8K and TabMWP the difference is within chance.** On TabMWP the gate also blocked many good corrections.
- **The weak point is the confidence score itself.** It tells right and wrong answers apart only a little better than guessing (AUROC about 0.62). A better score is the next step.

With only 200 questions per dataset, a single score can be off by about ±5 points near 17% and ±7 points near 45%. All the details are in [`results/tables/README.md`](results/tables/README.md) and [`reports/reproduction_notes.md`](reports/reproduction_notes.md).

![Fixed and broken answers with and without the gate](results/figures/fig4_fixed_vs_broken.png)

## How the gate works

Each CRITIC round proposes a new program. Before keeping it, the gate checks four things, in this order:

1. The new program crashed or gave no answer: keep the old one.
2. The old program had crashed: keep the new one.
3. Both give the same answer: keep the new one (nothing really changes).
4. They give different answers: keep the new one only if the model's confidence in it is at least 0.1 higher.

The confidence comes from asking the model to rate the program and its output from (A) "absolutely correct" to (D) "absolutely wrong", and reading how likely it finds each letter. This idea comes from Appendix D.1 of the CRITIC paper.

## Try it yourself

You need Python 3.10 or newer. Running the model needs an NVIDIA GPU (we used a free 16 GB T4 on Kaggle) and access to [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf) on Hugging Face.

```bash
git clone https://github.com/Humaima/critic-confidence-reproduction.git
cd critic-confidence-reproduction
pip install -r requirement.txt
python -m pytest tests -q          # should say 66 passed; no GPU needed
```

The datasets download by themselves into `data/raw/` the first time you use them. Put your Hugging Face token in the `HF_TOKEN` environment variable (on Kaggle or Colab, use their Secrets). Never commit a token.

**Remake the tables and figures from our saved results (no GPU):**

```bash
python -m scripts.make_phase5_figures
python -m scripts.tune_gate results/dev/gsm8k_dev_n200_critic_r4k_conf.jsonl results/dev/svamp_dev_n200_critic_r4k_conf.jsonl results/dev/tabmwp_dev_n200_critic_r4k_conf.jsonl
python -m scripts.summarize_critic results/test/svamp_test_n200_critic_r4k.jsonl results/test/svamp_test_n200_critic_gate_m0.1_r4k.jsonl
```

**Run the experiments again (GPU).** One command does each experiment. It saves after every batch, so if it stops, running it again carries on. Shown for GSM8K; swap in `svamp` or `tabmwp`.

```bash
# E1 and E2
python -m scripts.run_experiment --dataset gsm8k --method direct --n 200 --load_in_4bit
python -m scripts.run_experiment --dataset gsm8k --method pot --n 200 --load_in_4bit

# E3 and E4, starting from the PoT answers
python -m scripts.run_experiment --dataset gsm8k --method critic_no-tool --pot_file results/raw/gsm8k_test_n200_pot.jsonl --tag _r4k --load_in_4bit
python -m scripts.run_experiment --dataset gsm8k --method critic --pot_file results/raw/gsm8k_test_n200_pot.jsonl --tag _r4k --load_in_4bit

# E5, CRITIC with the gate
python -m scripts.run_experiment --dataset gsm8k --method critic_gate --margin 0.1 --pot_file results/raw/gsm8k_test_n200_pot.jsonl --tag _r4k --load_in_4bit
```

On one T4, CRITIC takes about 7 hours for 200 GSM8K questions, 3 hours for SVAMP and 4 hours for TabMWP. We ran everything on Kaggle with two GPUs, using the notebooks below.

## What is where

```text
src/
  data/dataset_loader.py        loads GSM8K, SVAMP and TabMWP; the fixed 200 test questions and the practice (dev) questions
  models/                       loads LLaMA-2-7B in 4-bit and generates text in batches without running out of memory
  tools/python_interpreter.py   runs each program safely in a separate process (3 s and 1 GB limits)
  methods/baselines.py          E1 (answer directly) and E2 (PoT)
  methods/critic.py             the CRITIC loop, copied line by line from the official code, with the gate plugged in
  methods/confidence_gate.py    the confidence score and the four gate rules
  methods/gate_replay.py        tries the gate on saved runs without a GPU (used to pick the margin)
  evaluation/                   answer checking and scoring, copied from the official CRITIC code
scripts/
  run_experiment.py             one command for every experiment (E1-E5)
  score_confidence.py           adds confidence scores to a saved CRITIC run
  tune_gate.py                  tries many margins on the practice questions and picks the best one
  summarize_critic.py           accuracy per round, fixed and broken answers, cost
  make_figures.py, make_phase5_figures.py   all the figures in the report
prompts/                        the original CRITIC prompts (unchanged) and our two confidence prompts
notebooks/                      the Colab and Kaggle notebooks we ran, with their outputs
results/
  dev/                          runs on the practice questions (used only to pick the margin)
  test/                         CRITIC (E3, E4) and gated CRITIC (E5) on the 200 test questions
  tables/README.md              every results table (A-E)
  figures/                      the report figures
reports/
  reproduction_notes.md         every run, every way we differ from the paper, and what we learned
  paper_notes.md                our reading notes on the CRITIC paper
tests/                          66 tests that run without a GPU (they use a fake model)
```

**Notebooks, in the order we ran them:**

| Notebook | What it does |
| --- | --- |
| `01_environment_setup` | First test of LLaMA-2 on Colab |
| `02b_phase3_batched_compare` | E1 and E2 on all three datasets |
| `03b_phase4_critic_keep_examples` (+ `_svamp`, `_tabmwp`) | E3 and E4, one dataset per run |
| `04_phase5_tune_gate` | CRITIC on the practice questions, confidence scores, picking the margin |
| `05_phase5_estimators` | Tries a second confidence prompt (yes/no); it was not better |
| `06_phase5_gated_test` | The final gated run (E5) on the test questions |

`02_phase3_baselines` and `03_phase4_critic` are early versions, kept for the record. The results of `03_phase4_critic` should not be used, because a prompt bug left out an important example.

## Where we differ from the paper

- We load the model in **4-bit** so it fits on a free 16 GB GPU.
- We use **200 random test questions** per dataset (the same ones for every method), not the full test sets, because of GPU time.
- LLaMA-2 can only read 4,096 tokens. The GSM8K CRITIC prompt is too long in about 9 of 10 rounds, so we leave out one example with a wrong program. We never leave out an example where the program is already right.

The full list is in [`reports/reproduction_notes.md`](reports/reproduction_notes.md).

## Team

| Member | Main work |
| --- | --- |
| Humaima Anwar | Model loading and generation, the Python tool, PoT and CRITIC runs, putting the gate into CRITIC, picking the margin, the final runs, figures and notes |
| Minahil Mehdi | Datasets, answer checking and metrics, the confidence score and gate rules |

We worked on one branch per task (`feature/m1-*`, `feature/m2-*`), combined our work in `dev` through reviewed pull requests, and `main` holds the final version.

## Credits

The CRITIC method, prompts and scoring code come from [microsoft/ProphetNet/CRITIC](https://github.com/microsoft/ProphetNet/tree/master/CRITIC) (Gou et al., ICLR 2024). The datasets are GSM8K, SVAMP and TabMWP from their original authors. Our code is under the MIT licence.

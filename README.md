# Confidence-Aware Tool-Interactive Self-Correction

MS AI, Generative AI course project (2 members).

We reproduce the **mathematical program synthesis** experiments of
[CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing (ICLR 2024)](https://arxiv.org/abs/2305.11738)
with **LLaMA-2-7B** on **GSM8K, SVAMP and TabMWP**, then add a **confidence gate** that decides whether
to keep or accept each correction. The goal of the gate is to reduce *correction-induced regression*:
correct answers that self-correction turns into wrong ones.

Official CRITIC code: [microsoft/ProphetNet/CRITIC](https://github.com/microsoft/ProphetNet/tree/master/CRITIC).
The 12 few-shot prompts in `prompts/` are copied from it unchanged.

## Status

| Phase | What | Status |
| --- | --- | --- |
| 0 | Repo, branches, prompts, notes | Done |
| 1 | LLaMA-2-7B loader, generation wrapper (batched, memory-safe) | Done |
| 2 | Dataset loaders, answer matching, metrics, tests | Done (Member 2) |
| 3 | E1 Vanilla, E2 Program-of-Thought (PoT) on all 3 datasets | Done (200-question pilots) |
| 4 | E3 CRITIC without tool, E4 CRITIC | GSM8K done; SVAMP and TabMWP waiting for Kaggle GPU quota |
| 5 | Confidence gate (our contribution) | In progress |

Results, deviations from the paper and the full run log: [`reports/reproduction_notes.md`](reports/reproduction_notes.md).
Filled results tables: [`results/tables/README.md`](results/tables/README.md).

## Results so far (LLaMA-2-7B, 4-bit, 200 test questions per dataset)

| Method | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- |
| E1 Vanilla | 3.0 (paper 6.5) | 42.5 (paper 40.7) | 27.0 (paper 21.2) |
| E2 PoT | 16.5 (paper 18.7) | 43.0 (paper 45.0) | 27.0 (paper 36.3) |
| E3 CRITIC without tool | 17.0 (paper: not reported for LLaMA-2) | pending | pending |
| E4 CRITIC | **18.0** (paper 20.7) | pending (paper 45.3) | pending (paper 41.0) |
| CRITIC* (oracle upper bound) | 22.0 (paper 24.3) | pending (paper 51.3) | pending (paper 55.3) |

Paper numbers: CRITIC Appendix D.5, Table 9 (LLaMA-2-7B, full test sets); the paper's main Table 2 uses LLaMA-2-70B. With 200 questions our margin
of error is about ±5 points near 17% and ±7 near 45%. On GSM8K, CRITIC adds +1.5 points over PoT
(paper +2.0) and CRITIC* adds +5.5 (paper +5.6). CRITIC still breaks 15% of correct PoT answers
(5 of 33), which is the problem the Phase 5 gate targets.

## Repository layout

```text
configs/                      (not used yet)
data/raw/                     downloaded datasets (git-ignored); data/README.md lists the sources
notebooks/
  01_environment_setup.ipynb              Phase 1: Colab setup, first LLaMA-2 test
  02_phase3_baselines.ipynb               Phase 3: first E1/E2 run on GSM8K (Colab, one question at a time)
  02b_phase3_batched_compare.ipynb        Phase 3: batched rerun + comparison, SVAMP/TabMWP pilots
  03-phase4-critic.ipynb                  Phase 4: first CRITIC run (_r4), SUPERSEDED (prompt-fitting bug)
  03b-phase4-critic-keep-examples.ipynb   Phase 4: final CRITIC run (_r4k), Kaggle 2x T4
prompts/{gsm8k,svamp,tabmwp}/{direct,pot,critic,critic_no-tool}.md   original CRITIC prompts
reports/
  paper_notes.md              reading notes with page numbers
  reproduction_notes.md       deviations from the paper, run log, findings
results/
  raw/                        results .jsonl files (git-ignored; kept in Google Drive / Kaggle output)
  tables/README.md            Tables A-D and the few-shot overlap check
scripts/
  run_experiment.py           one command for E1-E4 (used by the notebooks)
  summarize_critic.py         per-round accuracy, right/wrong transitions, cost
  check_prompt_overlap.py     test questions that also appear in the prompts
src/
  models/model_loader.py      LLaMA-2-7B, fp16 or 4-bit NF4
  models/generation.py        HFModel: generate, generate_batch (token-capped, OOM-safe), option_logprobs
  tools/python_interpreter.py safe_execute: runs a program in a separate process, 3 s timeout, 1 GB cap
  data/dataset_loader.py      GSM8K, SVAMP, TabMWP in one record format
  methods/prompts.py          builds the few-shot prompts in the original format
  methods/baselines.py        E1 Vanilla, E2 PoT (batched, resumable)
  methods/critic.py           E3/E4 CRITIC loop, line-by-line port of the repo's critic.py
  evaluation/critic_utils.py  answer functions copied from the CRITIC repo (finqa_equal, ...)
  evaluation/answer_parser.py answers_match (TabMWP: fractions as numbers, text case-insensitive)
  evaluation/metrics.py       stop rule, correction analysis (Member 2)
  evaluation/critic_eval.py   CRITIC / CRITIC* scoring, line-by-line port of the repo's evaluate.py
tests/                        34 tests, run without a GPU (fake models)
```

## Setup

```bash
git clone https://github.com/Humaima/critic-confidence-reproduction.git
cd critic-confidence-reproduction
git checkout dev
pip install -r requirement.txt                 # on Kaggle: skip torch (see notebook 03b, Step 3)
python -m src.data.dataset_loader --download   # datasets -> data/raw/
python -m pytest tests -q                      # expect 34 passed, no GPU needed
```

Model access: accept the licence at [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf)
and create a Hugging Face **Read** token. In Colab/Kaggle notebooks, the tokens are read from Secrets:
`HF_TOKEN` and `GITHUB_TOKEN`. Never commit a token.

## Phase 1: model and generation

- `load_model(load_in_4bit=True)` loads `meta-llama/Llama-2-7b-hf`. fp16 needs about 14 GB, so on a
  15 GB T4 we use 4-bit NF4. All our runs use 4-bit.
- `HFModel.generate_batch(prompts, max_new_tokens, temperature, stop)` generates several prompts at once
  with left padding. `max_batch_tokens` (10,000 on a T4) caps batch size x (prompt + new tokens); if the GPU
  still runs out of memory, the batch is split in half and the smaller size is kept.
- Check: `notebooks/01_environment_setup.ipynb`.

## Phase 2: data and evaluation

- `load_dataset(name, split="test", n=200, seed=0)` returns `{id, question, gt, table, table_title}`.
  Sources: GSM8K test (1,319), SVAMP (all 1,000), TabMWP `problems_test1k.json`. With `n=200, seed=0`
  every method gets the same random 200 questions.
- Scoring uses the CRITIC repo's `finqa_equal` (GSM8K, SVAMP) and `answers_match` for TabMWP.
- `python -m scripts.check_prompt_overlap` lists test questions that also appear in the prompts (7 / 3 / 3).

## Phase 3: baselines (E1 Vanilla, E2 PoT)

Run in Colab (T4) with `notebooks/02b_phase3_batched_compare.ipynb`, or from the command line:

```bash
python -m scripts.run_experiment --dataset gsm8k --method direct --n 200 --load_in_4bit   # E1
python -m scripts.run_experiment --dataset gsm8k --method pot    --n 200 --load_in_4bit   # E2
```

Output: `results/raw/<dataset>_test_n200_<method>.jsonl`, one line per question (question, gold answer,
program, execution report, prediction, tokens, seconds). Re-running the same command resumes.
Change `--tag` (or the file name) whenever the loader, prompts or scoring change.

Files used as Phase 4 input: `gsm8k_test_n200_pot_batched.jsonl`, `svamp_test_n200_pot_batched.jsonl`,
`tabmwp_test_n200_pot_v2.jsonl` (in Google Drive `MyDrive/critic_results/` and the Kaggle dataset
`critic-results`).

## Phase 4: CRITIC (E3 without tool, E4 with tool)

CRITIC starts from the PoT answers and runs 4 rounds of: critique the program (with the execution result
for E4, without it for E3), write a new program, run it. Settings follow the repo's
`scripts/run_program_critic.sh`: temperature 0.5, 500 tokens for the critique, 400 for the program.

Run on **Kaggle, GPU T4 x2** with `notebooks/03b-phase4-critic-keep-examples.ipynb`
(E4 on GPU 0, E3 on GPU 1; Save Version -> Save & Run All (Commit); about 7 hours per 200 questions).
From the command line:

```bash
python -m scripts.run_experiment --dataset gsm8k --method critic \
    --pot_file results/raw/gsm8k_test_n200_pot_batched.jsonl --out_dir results/raw --tag _r4k --load_in_4bit
python -m scripts.run_experiment --dataset gsm8k --method critic_no-tool \
    --pot_file results/raw/gsm8k_test_n200_pot_batched.jsonl --out_dir results/raw --tag _r4k --load_in_4bit
```

Output: `results/raw/gsm8k_test_n200_critic_r4k.jsonl` (each line: the 5 answers, round 0 = PoT, plus
programs, critiques, tokens, seconds, and which few-shot examples were dropped).

Evaluate:

```bash
python -m src.evaluation.critic_eval results/raw/gsm8k_test_n200_critic_r4k.jsonl   # CRITIC and CRITIC*, like the repo
python -m scripts.summarize_critic   results/raw/gsm8k_test_n200_critic_r4k.jsonl   # + transitions, regression, cost
```

Important detail: LLaMA-2 reads at most 4,096 tokens, and the GSM8K CRITIC prompt plus the question
and a 500-token critique often does not fit. We then drop the longest *wrong-program* few-shot example and
never the examples whose program is already correct (GSM8K example 1, SVAMP examples 2 and 4).
Dropping example 1 instead (run `_r4`) made CRITIC break 24% of correct answers; see the notes.

## Phase 5 (in progress): confidence gate

Planned: a confidence score for each program (Appendix D.1 style: A/B/C/D options, weighted
probabilities), a rule that accepts a revision only if its confidence beats the previous program's by a
margin, thresholds chosen on dev questions only, and an offline replay on the Phase 4 files before
the final GPU runs.

## Team and branches

| Member | Owns |
| --- | --- |
| Member 1 | model wrapper, Python tool, baselines, CRITIC loop, selective-correction rule and integration |
| Member 2 | datasets, answer matching, metrics, confidence score, threshold study |

`main` = graded version, `dev` = integration, `feature/m1-*` and `feature/m2-*` = one branch per task.
Every change goes into `dev` through a pull request reviewed by the other member.

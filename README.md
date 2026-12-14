# Confidence-Aware Tool-Interactive Self-Correction

A 2-person project for the Generative AI course, MS AI, 3rd semester.

## What this project is about

Language models can be asked to check and fix their own answers. The CRITIC paper ([ICLR 2024](https://arxiv.org/abs/2305.11738)) does this with a tool: for a math question the model writes a Python program, runs it, reads the result, criticises its own program and writes a better one.

The catch is that this sometimes turns a **right** answer into a **wrong** one. We call that a *correction-induced regression*.

Our project has two parts:

1. **Reproduce** CRITIC's math experiments with **LLaMA-2-7B** on three datasets: GSM8K, SVAMP and TabMWP.
2. **Add a confidence gate** (our own contribution): before keeping a correction, the model rates how confident it is in the old and the new answer, and the change is only kept if the new one clearly wins. The goal is fewer broken answers.

The official CRITIC code is [microsoft/ProphetNet/CRITIC](https://github.com/microsoft/ProphetNet/tree/master/CRITIC). Our 12 prompt files in `prompts/` are copied from it unchanged.

## Progress

| Phase | What | Status |
| --- | --- | --- |
| 0 | Repo, branches, prompts, notes | done |
| 1 | Loading LLaMA-2-7B and generating text (in batches, without running out of GPU memory) | done |
| 2 | Loading the datasets, checking answers, metrics, tests | done (Member 2) |
| 3 | E1 Vanilla and E2 Program-of-Thought (PoT) on all 3 datasets | done (200 questions each) |
| 4 | E3 CRITIC without the tool and E4 CRITIC on all 3 datasets | done (200 questions each) |
| 5 | The confidence gate (our contribution), E5 on all 3 datasets | done (200 questions each) |

The full story of every run, and every place where we did something differently from the paper, is in [`reports/reproduction_notes.md`](reports/reproduction_notes.md). The results tables are in [`results/tables/README.md`](results/tables/README.md).

## Results (LLaMA-2-7B, 4-bit, the same 200 test questions per dataset)

Accuracy in %. Paper numbers are in brackets (CRITIC Appendix D.5, Table 9, LLaMA-2-7B, full test sets). The paper has no "CRITIC without the tool" number for any LLaMA-2 model, so E3 shows only our own result.

| Method | GSM8K | SVAMP | TabMWP |
| --- | --- | --- | --- |
| E1 Vanilla: answer directly | 3.0 (6.5) | 42.5 (40.7) | 27.0 (21.2) |
| E2 PoT: write a Python program | 16.5 (18.7) | 43.0 (45.0) | 27.0 (36.3) |
| E3 CRITIC without the tool | 17.0 (no paper number) | 40.0 (no paper number) | 33.0 (no paper number) |
| E4 CRITIC | **18.0** (20.7) | **39.0** (45.3) | **33.5** (41.0) |
| CRITIC* (best case, uses the right answer) | 22.0 (24.3) | 46.5 (51.3) | 45.0 (55.3) |
| Change from PoT to CRITIC | +1.5 (+2.0) | -4.0 (+0.3) | +6.5 (+4.7) |
| Right answers that CRITIC broke | 5 of 33 (15%) | 10 of 86 (12%) | 16 of 54 (30%) |
| **E5 CRITIC + confidence gate (ours)** | **18.5** (no paper number) | **44.0** (no paper number) | **31.5** (no paper number) |
| Right answers that E5 broke | 0 of 33 (0%) | 0 of 86 (0%) | 0 of 54 (0%) |

In short:

- With only 200 questions, a single score can be off by about ±5 points near 17% and ±7 points near 45%.
- CRITIC's gain over PoT is close to the paper on GSM8K and TabMWP. On SVAMP it lost 4 points where the paper gained 0.3.
- On every dataset CRITIC broke 12-30% of the answers that were already right. That is the problem the Phase 5 gate goes after.
- The CRITIC* row shows how much better CRITIC could be if it always kept the right answer when it found one.
- E5 is CRITIC with our confidence gate (margin 0.1, chosen on separate dev questions). It broke no right answers on any dataset. Against E4 it is +0.5 on GSM8K, +5.0 on SVAMP (the only clear change, p = 0.006) and -2.0 on TabMWP, where the gate also blocked many good fixes. Details in Table E of [`results/tables/README.md`](results/tables/README.md).

## Folders and files

```text
configs/                      (not used yet)
data/raw/                     downloaded datasets (not in git); data/README.md lists the sources
notebooks/
  01_environment_setup.ipynb                    Phase 1: Colab setup, first LLaMA-2 test
  02_phase3_baselines.ipynb                     Phase 3: first E1/E2 run on GSM8K (Colab, one question at a time)
  02b_phase3_batched_compare.ipynb              Phase 3: batched re-run and comparison, SVAMP/TabMWP pilots
  03-phase4-critic.ipynb                        Phase 4: first CRITIC run (_r4). Do not use: prompt-cutting bug
  03b-phase4-critic-keep-examples.ipynb         Phase 4: final CRITIC run on GSM8K (_r4k), Kaggle 2x T4
  03b-phase4-critic-keep-examples-svamp.ipynb   Phase 4: final CRITIC run on SVAMP (_r4k), with outputs
  03b-phase4-critic-keep-examples-tabmwp.ipynb  Phase 4: final CRITIC run on TabMWP (_r4k), with outputs
prompts/{gsm8k,svamp,tabmwp}/{direct,pot,critic,critic_no-tool}.md   the original CRITIC prompts (do not edit)
reports/
  paper_notes.md              our reading notes, with page numbers
  reproduction_notes.md       every run, every difference from the paper, what we learned
results/
  raw/                        results files (.jsonl, not in git; kept in Google Drive and the Kaggle outputs)
  figures/                    figures for the report
  tables/README.md            Tables A-D and the prompt-overlap check
scripts/
  run_experiment.py           one command for E1-E4 (the notebooks use it)
  summarize_critic.py         accuracy per round, fixed/broken counts, cost
  check_prompt_overlap.py     finds test questions that also appear in the prompts
  make_figures.py             makes the report figures from the results files
src/
  models/model_loader.py      loads LLaMA-2-7B in 16-bit or 4-bit
  models/generation.py        generate, generate_batch (memory-safe), option_logprobs
  tools/python_interpreter.py runs a program in a separate process (3 s and 1 GB limits)
  data/dataset_loader.py      GSM8K, SVAMP and TabMWP in one format
  methods/prompts.py          builds the prompts in the original format
  methods/baselines.py        E1 Vanilla and E2 PoT (batched, can resume)
  methods/critic.py           E3/E4 CRITIC loop, copied line by line from the official critic.py
  evaluation/critic_utils.py  answer-checking functions copied from the CRITIC repo
  evaluation/answer_parser.py answers_match (TabMWP: fractions as numbers, text ignoring capitals)
  evaluation/metrics.py       stop rule and correction analysis (Member 2)
  evaluation/critic_eval.py   CRITIC / CRITIC* scoring, copied line by line from the official evaluate.py
tests/                        36 tests that run without a GPU (they use fake models)
```

## Setup

```bash
git clone https://github.com/Humaima/critic-confidence-reproduction.git
cd critic-confidence-reproduction
git checkout dev
pip install -r requirement.txt                 # on Kaggle, skip torch (see notebook 03b, Step 3)
python -m src.data.dataset_loader --download   # datasets go to data/raw/
python -m pytest tests -q                      # should say 36 passed; no GPU needed
```

To use the model, accept the licence on [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf) and create a Hugging Face **Read** token. The notebooks read two secrets, `HF_TOKEN` and `GITHUB_TOKEN`, from Colab or Kaggle Secrets. Never commit a token.

## Phase 1: the model

**What it does.** Loads `meta-llama/Llama-2-7b-hf` and gives every later step the same three functions: `generate`, `generate_batch` and `option_logprobs`.

**How to run it**
1. Accept the licence on [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf) and make a Hugging Face Read token.
2. Open `notebooks/01_environment_setup.ipynb` in Colab with a **T4 GPU**, add the secrets `HF_TOKEN` and `GITHUB_TOKEN`, and run it from top to bottom.
3. Check that the model loads (about 4.3 GB of GPU memory in 4-bit) and writes a short Python program for "What is 12 * 7?".

**Good to know.** The full 16-bit model needs about 14 GB, which does not leave enough room on a 15 GB T4, so every run uses **4-bit**. `generate_batch` answers several questions at once. `max_batch_tokens` (10,000 on a T4) limits how much goes into one batch, and if the GPU still runs out of memory, the batch is split in half and the smaller size is kept for the rest of the run.

## Phase 2: data and scoring (Member 2)

**What it does.** Loads all three datasets into one format and checks answers the same way as the CRITIC code.

**How to run it**
1. `python -m src.data.dataset_loader --download` downloads GSM8K (1,319 test questions), SVAMP (all 1,000) and TabMWP (`problems_test1k.json`) into `data/raw/`.
2. `python -m pytest tests -q` should say **36 passed**.
3. `python -m scripts.check_prompt_overlap` lists test questions that also appear in the prompt examples (7 GSM8K, 3 SVAMP, 2 TabMWP; only 2 of them are in our 200-question pilots).

**Good to know.** `load_dataset(name, split="test", n=200, seed=0)` gives every method the same random 200 questions. Each one looks like `{id, question, gt, table, table_title}`. GSM8K and SVAMP answers are checked with the repo's `finqa_equal`. TabMWP uses `answers_match`, which compares fractions as numbers and text without caring about capital letters.

## Phase 3: baselines (E1 Vanilla, E2 PoT)

**What it does.** E1 asks the model for the answer straight away. E2 (Program-of-Thought) asks it to write a Python program and runs it. The PoT answers are where CRITIC starts.

**How to run it**
1. Open `notebooks/02b_phase3_batched_compare.ipynb` in Colab (T4), add the secrets, and choose Runtime > Run all. Results are saved to Google Drive (`MyDrive/critic_results/`) after every batch, so if Colab disconnects, running it again carries on where it stopped.
2. Or from the command line:
   ```bash
   python -m scripts.run_experiment --dataset gsm8k --method direct --n 200 --load_in_4bit   # E1
   python -m scripts.run_experiment --dataset gsm8k --method pot    --n 200 --load_in_4bit   # E2
   ```
3. Repeat for `svamp` and `tabmwp`. On a T4 this takes about 2-4 minutes (E1) and 11-27 minutes (E2) per dataset.
4. Compare the printed accuracy with the paper (table above) and add a row to the run log in `reports/reproduction_notes.md`.

**Output.** `<dataset>_test_n200_<method>.jsonl`, one line per question with the question, the right answer, the program, whether it ran, the prediction, tokens and seconds. Running the same command again resumes.

**Watch out:** give the output a new name (`--tag`) whenever you change the loader, the prompts or the scoring. Otherwise resume mixes two different runs in one file (this happened to us with TabMWP).

**Files that Phase 4 starts from:** `gsm8k_test_n200_pot_batched.jsonl`, `svamp_test_n200_pot_batched.jsonl` and `tabmwp_test_n200_pot_v2.jsonl` (in Google Drive and in the Kaggle dataset `critic-results`). The TabMWP `_batched` files are old and should not be used.

## Phase 4: CRITIC (E3 without the tool, E4 with the tool)

**What it does.** Starting from the PoT answer, CRITIC repeats 4 rounds of: criticise the program (E4 also sees what happened when the program ran; E3 does not), write a new program, run it. The settings follow the official run script: temperature 0.5, up to 500 tokens for the critique and 400 for the program, always 4 rounds. Scoring follows the official `evaluate.py`: **CRITIC** freezes an answer once it is the same 3 times in a row; **CRITIC\*** (best case) stops at the first right answer.

**How to run it (Kaggle, 2x T4 GPUs)**
1. One-time setup: verify your phone number on Kaggle. Make a Kaggle dataset called `critic-results` with the three PoT files above. In the notebook, add that dataset as an **Input**, choose **GPU T4 x2**, turn **Internet on**, and add the secrets `HF_TOKEN` and `GITHUB_TOKEN`.
2. Import `notebooks/03b-phase4-critic-keep-examples.ipynb` from GitHub. In Step 1 of the notebook keep `TAG = "_r4k"` and set `JOBS` to **one dataset per run**, for example `[("svamp", "critic"), ("svamp", "critic_no-tool")]`. E4 then runs on GPU 0 and E3 on GPU 1 at the same time.
3. The first time, run Steps 1-6 by hand with `RUN_TIMING_TEST = True`. The tests should say `36 passed`, and the timing summary should show no "longest prompt" warnings and never leave out GSM8K example 1.
4. Stop the session, set `RUN_TIMING_TEST = False`, and click **Save Version > Save & Run All (Commit)**. It keeps running for up to 12 hours with your laptop off. Our run times: GSM8K 6.8 h, SVAMP 3.0 h, TabMWP 3.8 h. Kaggle's GPU hours are a weekly allowance (your profile shows when it resets).
5. To carry on from an earlier run, add that run's **Notebook output** as an extra input. Step 1 copies the finished questions in.
6. When it is done, download `phase4_results.zip` from the Output tab and copy the `.jsonl` files to `MyDrive/critic_results/`.
7. Score and log it:
   ```bash
   python -m src.evaluation.critic_eval results/raw/gsm8k_test_n200_critic_r4k.jsonl   # CRITIC and CRITIC*, printed like the official code
   python -m scripts.summarize_critic   results/raw/gsm8k_test_n200_critic_r4k.jsonl   # plus fixed/broken counts and cost
   ```
   Then tick the Phase 4 checklist in `reports/reproduction_notes.md` and add the run-log row.
8. Re-make the report figures:
   ```bash
   python -m scripts.make_figures --results "G:/My Drive/critic_results" --out results/figures
   ```

The same job from the command line:
```bash
python -m scripts.run_experiment --dataset gsm8k --method critic \
    --pot_file results/raw/gsm8k_test_n200_pot_batched.jsonl --out_dir results/raw --tag _r4k --load_in_4bit
```

**Output.** `<dataset>_test_n200_critic_r4k.jsonl` (E4) and `..._critic_no-tool_r4k.jsonl` (E3). Each line holds the 5 answers (round 0 is PoT), the 5 programs and what happened when they ran, the 4 critiques, tokens, seconds, and which prompt examples were left out.

**An important detail: fitting into 4,096 tokens.** LLaMA-2 can only read 4,096 tokens. The GSM8K CRITIC prompt plus the question plus room for a 500-token critique does not fit in about 92% of rounds, so we leave out one example: the longest one with a wrong program (GSM8K example 4). We never leave out the examples where the program is already correct (GSM8K example 1, SVAMP examples 2 and 4), because they are the only ones that show the model when *not* to change its answer. In our first run (`_r4`, notebook `03-phase4-critic.ipynb`) we left out example 1 by mistake, and CRITIC broke 24% of right answers and ended below PoT. SVAMP and TabMWP prompts always fitted.

## Phase 5 (in progress): the confidence gate

The plan:

1. Give each program a confidence score. The model answers a multiple-choice question about its own answer (A to D, from "absolutely correct" to "absolutely wrong", like Appendix D.1 of the paper), and we take a weighted average of the option probabilities.
2. Keep a correction only if its confidence beats the old program's by a set margin.
3. Choose that margin on dev questions only, never on the test questions (dev questions never overlap the 200-question test pilot; see `data/README.md`).
4. Try the rule first on the saved Phase 4 files (no GPU needed), then do the final GPU runs.

## Team and branches

| Member | Owns |
| --- | --- |
| Member 1 | model code, Python tool, baselines, CRITIC loop, the keep-or-change rule and putting it into CRITIC |
| Member 2 | datasets, answer checking, metrics, the confidence score, the threshold study |

Branches: `main` is the graded version, `dev` is where we combine our work, and `feature/m1-*` and `feature/m2-*` are one branch per task. Every change goes into `dev` through a pull request that the other member reviews.

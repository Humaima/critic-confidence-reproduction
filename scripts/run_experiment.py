"""Run experiments from the command line (used by the Kaggle notebook, one process per GPU).

Examples (from the repo root):
  # Phase 3
  python -m scripts.run_experiment --dataset gsm8k --method pot --n 200 --load_in_4bit
  # Phase 4: E4 CRITIC and E3 CRITIC without tool, starting from a Phase 3 PoT file
  python -m scripts.run_experiment --dataset gsm8k --method critic \\
      --pot_file /kaggle/input/critic-results/gsm8k_test_n200_pot_batched.jsonl \\
      --out_dir /kaggle/working/results --load_in_4bit
  python -m scripts.run_experiment --dataset gsm8k --method critic_no-tool --pot_file ... --out_dir ...
  # Phase 5: E5 CRITIC + confidence gate (output name gets _m<margin>, so margins never share a file)
  python -m scripts.run_experiment --dataset gsm8k --method critic_gate --margin 0.1 --pot_file ... --out_dir ...
Re-running the same command resumes: finished questions are skipped.
"""
import argparse
import os
import random

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "svamp", "tabmwp"])
    ap.add_argument("--method", default="pot", choices=["direct", "pot", "critic", "critic_no-tool", "critic_gate"])
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--n", type=int, default=-1, help="-1 = all questions (CRITIC: all rows of the PoT file)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pot_file", default=None, help="Phase 3 PoT results (required for critic methods)")
    ap.add_argument("--out_dir", default="results/raw")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. _v2")
    ap.add_argument("--max_iter", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_batch_tokens", type=int, default=10000)
    ap.add_argument("--early_stop", action="store_true",
                    help="stop a question once its answer repeats 3 times (faster; CRITIC* not comparable)")
    ap.add_argument("--margin", type=float, default=0.0,
                    help="critic_gate: keep a change only if conf_new - conf_old >= margin (pick on dev only)")
    ap.add_argument("--estimator", default="options", choices=["options", "yesno"],
                    help="critic_gate: which confidence prompt the gate uses (choose on dev only)")
    ap.add_argument("--load_in_4bit", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.method.startswith("critic") and not (args.pot_file and os.path.exists(args.pot_file)):
        raise SystemExit(f"--pot_file is required for {args.method} and must exist (got {args.pot_file})")

    from src.models.model_loader import load_model      # imported here so --help works without a GPU
    from src.models.generation import HFModel
    model, tok = load_model(load_in_4bit=args.load_in_4bit)
    llm = HFModel(model, tok, seed=args.seed, max_batch_tokens=args.max_batch_tokens)

    if args.method.startswith("critic"):
        # name after the PoT file: gsm8k_test_n200_pot_batched.jsonl -> gsm8k_test_n200_critic.jsonl
        prefix = os.path.basename(args.pot_file).split("_pot")[0]
        if args.n > 0:
            prefix += f"_first{args.n}"
    else:
        prefix = f"{args.dataset}_{args.split}_n{args.n if args.n > 0 else 'all'}"
    method_name = args.method + (f"_m{args.margin:g}" if args.method == "critic_gate" else "")
    if args.method == "critic_gate" and args.estimator != "options":
        method_name += f"_{args.estimator}"
    out_path = os.path.join(args.out_dir, f"{prefix}_{method_name}{args.tag}.jsonl")
    if args.method in ("direct", "pot"):
        from src.data.dataset_loader import load_dataset
        from src.methods.baselines import run_baseline
        samples = load_dataset(args.dataset, args.split, args.n, args.seed)
        run_baseline(llm, args.dataset, samples, args.method, out_path=out_path, batch_size=args.batch_size)
    else:
        from src.methods.critic import run_critic
        from scripts.summarize_critic import print_summary
        gate = None
        if args.method == "critic_gate":
            from src.methods.confidence_gate import ConfidenceGate
            gate = ConfidenceGate(llm, accept_margin=args.margin, estimator=args.estimator)
        run_critic(llm, args.dataset, args.pot_file, out_path,
                   use_tool=(args.method != "critic_no-tool"), max_iter=args.max_iter,
                   temperature=args.temperature, batch_size=args.batch_size,
                   early_stop=args.early_stop, n=args.n, gate=gate)
        print_summary(out_path)


if __name__ == "__main__":
    main()

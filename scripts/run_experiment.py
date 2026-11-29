"""Run experiments. Phase 3 supports: direct (E1) and pot (E2).
Examples (from the repo root):
  python -m scripts.run_experiment --dataset gsm8k --method direct --n 20
  python -m scripts.run_experiment --dataset gsm8k --method pot --n 200 --load_in_4bit
"""
import argparse
import random

import numpy as np

from src.data.dataset_loader import load_dataset
from src.methods.baselines import run_baseline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "svamp", "tabmwp"])
    ap.add_argument("--method", default="pot",
                    choices=["direct", "pot", "critic", "critic_no-tool", "critic_gate"])
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--n", type=int, default=-1, help="-1 = all questions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_iter", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--skip", type=float, default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    from src.models.model_loader import load_model      # imported here so --help works without a GPU
    from src.models.generation import HFModel
    model, tok = load_model(load_in_4bit=args.load_in_4bit)
    llm = HFModel(model, tok, seed=args.seed)

    prefix = f"results/raw/{args.dataset}_{args.split}_n{args.n}"
    if args.method in ("direct", "pot"):
        samples = load_dataset(args.dataset, args.split, args.n, args.seed)
        run_baseline(llm, args.dataset, samples, args.method, out_path=f"{prefix}_{args.method}.jsonl")
    else:
        # Phase 4 and 5 code goes here (critic.py and confidence_gate.py do not exist yet)
        raise NotImplementedError(f"{args.method} arrives in Phase 4/5")


if __name__ == "__main__":
    main()
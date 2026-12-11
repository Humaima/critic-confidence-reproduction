"""Step 5.4 (GPU part): add the model's confidence for every program in a CRITIC results file.

For each question it scores rounds 0-4 with ConfidenceGate.confidence (the A/B/C/D prompt from
prompts/confidence/default.md), the same score the gate uses inside CRITIC. Programs that crashed
or gave no answer get None (the gate never needs their confidence). Identical programs in one
question are scored once. This is one forward pass per program, no text generation, so it is
much faster than CRITIC: roughly 10-20 minutes per 200-question file on a T4.

Usage (repo root):
    python -m scripts.score_confidence --in_file results/gsm8k_dev_n200_critic_r4k.jsonl --load_in_4bit
Writes <in_file without .jsonl>_conf.jsonl, one line per question with a new "conf" list.
Re-running resumes: questions already in the output are skipped.
"""
import argparse
import json
import os

from tqdm import tqdm


def score_rows(gate, rows, out_path):
    from src.methods.baselines import load_done
    done = load_done(out_path)
    todo = [r for r in rows if r["id"] not in done]
    if done:
        print(f"Resuming: {len(done)} already in {out_path}, {len(todo)} to go")
    with open(out_path, "a", encoding="utf-8") as w:
        for r in tqdm(todo, desc=os.path.basename(out_path)):
            cache, conf = {}, []
            for code, report, pred in zip(r["code"], r["report"], r["pred"]):
                if pred is None or report != "Done":
                    conf.append(None)
                    continue
                key = (code.strip(), json.dumps(pred))
                if key not in cache:
                    cache[key] = round(gate.confidence(r, code, report, pred), 5)
                conf.append(cache[key])
            w.write(json.dumps({**r, "conf": conf}) + "\n")
            w.flush()
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_file", required=True, help="a CRITIC results file (plain CRITIC, not gated)")
    ap.add_argument("--out_file", default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    a = ap.parse_args()
    out = a.out_file or a.in_file[:-len(".jsonl")] + "_conf.jsonl"
    with open(a.in_file, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]

    from src.models.model_loader import load_model
    from src.models.generation import HFModel
    from src.methods.confidence_gate import ConfidenceGate
    model, tok = load_model(load_in_4bit=a.load_in_4bit)
    gate = ConfidenceGate(HFModel(model, tok))
    score_rows(gate, rows, out)
    print("saved", out)


if __name__ == "__main__":
    main()

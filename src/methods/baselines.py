"""E1 Vanilla and E2 Program-of-Thought (Phase 3, Member 1).

Port of CRITIC/src/program/inference.py with the OpenAI call replaced by our HF model.
Output: one JSON line per question in results/raw/<dataset>_<method>.jsonl
(the PoT file is the input of the CRITIC run).
"""
import json
import os
import time

from tqdm import tqdm

from src.evaluation.answer_parser import finqa_equal, floatify_ans, normalize_answer
from src.methods.prompts import build_initial_prompt
from src.tools.python_interpreter import safe_execute


def run_baseline(llm, dataset_name, samples, method="pot", out_path=None):
    assert method in ("pot", "direct")
    out_path = out_path or f"results/raw/{dataset_name}_{method}.jsonl"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    correct = 0
    with open(out_path, "w", encoding="utf-8") as writer:
        for sample in tqdm(samples, desc=f"{dataset_name}-{method}"):
            t0 = time.time()
            prompt = build_initial_prompt(dataset_name, method, sample)
            stop = ["\n\n", "---"]   # repo uses "\n\n"; "---" separates TabMWP examples
            text, n_in, n_out = llm.generate(prompt, max_new_tokens=400, temperature=0.0, stop=stop)

            record = {**sample, "tokens": n_in + n_out}
            if method == "pot":
                ans, report = safe_execute(text)
                record.update(code=[text], report=report, pred=floatify_ans(ans), tool_calls=1)
            else:
                record.update(raw_output=text, pred=normalize_answer(text.strip()), tool_calls=0)
            record["latency_s"] = round(time.time() - t0, 2)
            record["is_correct"] = finqa_equal(record["pred"], sample["gt"])
            correct += record["is_correct"]
            writer.write(json.dumps(record) + "\n")
            writer.flush()
    print(f"{dataset_name} {method} accuracy: {100 * correct / max(len(samples), 1):.1f}%  -> {out_path}")
    return out_path

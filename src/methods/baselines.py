"""E1 Vanilla and E2 Program-of-Thought (Phase 3, Member 1).

Port of CRITIC/src/program/inference.py with the OpenAI call replaced by our HF model.
Output: one JSON line per question in results/raw/<dataset>_<method>.jsonl
(the PoT file is the input of the CRITIC run).

FIX 3: batched generation (batch_size questions per model call).
FIX 4: resume. Re-running with the same out_path skips questions already saved,
       so a Colab/Kaggle disconnect only loses the batch in progress.
"""
import json
import os
import time

from tqdm import tqdm

from src.evaluation.answer_parser import answers_match, floatify_ans, normalize_answer
from src.methods.prompts import build_initial_prompt
from src.tools.python_interpreter import safe_execute

STOP = ["\n\n", "---"]   # repo uses "\n\n"; "---" separates TabMWP examples


def load_done(path):
    """Keep complete lines only (drops a half-written last line), return finished ids."""
    rows = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return {r["id"] for r in rows}


def _generate(llm, prompts):
    """Use batched generation when the model wrapper has it (tests may pass a simple fake)."""
    if hasattr(llm, "generate_batch"):
        return llm.generate_batch(prompts, max_new_tokens=400, temperature=0.0, stop=STOP)
    return [llm.generate(p, max_new_tokens=400, temperature=0.0, stop=STOP) for p in prompts]


def run_baseline(llm, dataset_name, samples, method="pot", out_path=None, batch_size=8):
    assert method in ("pot", "direct")
    out_path = out_path or f"results/raw/{dataset_name}_{method}.jsonl"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    done = load_done(out_path)
    todo = [s for s in samples if s["id"] not in done]
    if done:
        print(f"Resuming: {len(done)} already in {out_path}, {len(todo)} to go")

    with open(out_path, "a", encoding="utf-8") as writer, \
            tqdm(total=len(todo), desc=f"{dataset_name}-{method}") as bar:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            t0 = time.time()
            prompts = [build_initial_prompt(dataset_name, method, s) for s in batch]
            outputs = _generate(llm, prompts)
            per_question = (time.time() - t0) / len(batch)

            for sample, (text, n_in, n_out) in zip(batch, outputs):
                record = {**sample, "tokens": n_in + n_out}
                if method == "pot":
                    ans, report = safe_execute(text)
                    record.update(code=[text], report=report, pred=floatify_ans(ans), tool_calls=1)
                else:
                    pred = normalize_answer(text.strip())
                    if pred is None and dataset_name == "tabmwp":   # text answers like "surplus"
                        pred = text.strip().split("\n")[0]
                    record.update(raw_output=text, pred=pred, tool_calls=0)
                record["latency_s"] = round(per_question, 2)
                record["is_correct"] = answers_match(record["pred"], sample["gt"], dataset_name)
                writer.write(json.dumps(record) + "\n")
            writer.flush()                     # one batch saved at a time
            bar.update(len(batch))

    # accuracy over everything in the file (old + new rows), restricted to this sample set
    wanted = {s["id"] for s in samples}
    rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
    rows = [r for r in rows if r["id"] in wanted]
    acc = 100 * sum(r["is_correct"] for r in rows) / max(len(rows), 1)
    print(f"{dataset_name} {method} accuracy: {acc:.1f}% on {len(rows)} questions -> {out_path}")
    return out_path

"""E3 CRITIC without tool and E4 CRITIC (Phase 4, Member 1).

Port of CRITIC/src/program/critic.py (official run script: scripts/run_program_critic.sh):
  - starts from a PoT results file (greedy initial programs, Phase 3)
  - max_iter = 4 corrections, sampling temperature 0.5
  - critique: 500 tokens, stop ["Here's", "---"]; new code: 400 tokens, stop ["```", "---"]
  - criticise the latest program whose answer is not None (base_idx)
  - if the new code equals the old code, keep the old code/report/answer
  - use_tool=False (E3) removes the "Execution:" and "Output:" lines; code is still run for scoring
Additions (do not change results):
  - batched: several questions per model call (llm.generate_batch)
  - all 4 rounds are always run (early_stop=False, the default), exactly like the repo, so
    CRITIC* (oracle) can use every round. early_stop=True stops a question once its answer is
    the same 3 times in a row: CRITIC accuracy is unchanged but CRITIC* can come out lower.
    Use it only for quick checks (e.g. Phase 5 threshold tuning), never for reported numbers.
  - resume: re-running with the same out_path skips questions already saved.
  - fit to 4,096 tokens: LLaMA-2 reads at most 4,096 tokens, and its tokenizer needs more tokens
    than GPT-3's for the same text, so the GSM8K prompt + question + 500-token critique often does
    not fit. Then whole few-shot examples are dropped, LONGEST FIRST, but never the examples whose
    program is already correct (KEEP_EXAMPLES): they are the only ones that teach the model to keep
    a correct answer. (Run _r4 dropped from the start, which always removed GSM8K example 1, the only
    correct-program example, and CRITIC broke 24% of correct answers.) Saved per round in
    "examples_dropped" (how many) and "examples_dropped_which" (which), reported by summarize_critic.
"""
import json
import os
import re
import time

from tqdm import tqdm

from src.evaluation.answer_parser import answers_match, floatify_ans, remove_comment
from src.methods.baselines import load_done
from src.methods.prompts import load_prompt, question_block
from src.tools.python_interpreter import safe_execute

STOP_CRITIQUE = ["Here's", "---"]
STOP_CODE = ["```", "---"]
MAX_CONTEXT = 4096
CRITIQUE_TOKENS, CODE_TOKENS = 500, 400


# Few-shot examples (1-based, in file order) whose program is ALREADY CORRECT and whose critique
# says to keep it. They are the only examples that teach "do not change a correct answer", so
# they are never dropped. gsm8k: ex 1 ("the answer 22000 is reasonable"); svamp: ex 2 and 4
# ("There is no problem with the above code"); tabmwp: none (all four fix a wrong program).
KEEP_EXAMPLES = {"gsm8k": (1,), "svamp": (2, 4), "tabmwp": ()}


def split_examples(prompt):
    """Split a few-shot prompt into its examples and the separator between them ('---' lines)."""
    seps = re.findall(r"\n+---\n+", prompt)
    sep = seps[0] if seps else "\n\n---\n\n"
    examples = [e.strip() for e in re.split(r"^---$", prompt, flags=re.M) if e.strip()]
    return examples, sep


def fit_prompt(llm, prompt, rest, max_new_tokens, keep=()):
    """Return (prompt + rest, numbers of the examples dropped).

    The full original prompt is used whenever prompt + rest + max_new_tokens fits in 4,096 tokens.
    Otherwise whole examples are dropped, longest first, never one listed in `keep`
    (the correct-program examples), until it fits. The remaining examples keep their order.
    """
    if not hasattr(llm, "count_tokens") or llm.count_tokens(prompt + rest) + max_new_tokens <= MAX_CONTEXT:
        return prompt + rest, []
    examples, sep = split_examples(prompt)
    numbered = list(enumerate(examples, start=1))
    order = sorted((n for n, _ in numbered if n not in keep), key=lambda n: -len(examples[n - 1]))
    order += sorted((n for n, _ in numbered if n in keep), key=lambda n: -len(examples[n - 1]))
    dropped = []
    for n in order[:-1]:                                   # always keep at least one example
        dropped.append(n)
        kept = [e for i, e in numbered if i not in dropped]
        trimmed = sep.join(kept) + sep
        if llm.count_tokens(trimmed + rest) + max_new_tokens <= MAX_CONTEXT:
            return trimmed + rest, sorted(dropped)
    return trimmed + rest, sorted(dropped)


def carried(preds):
    """None (crashed) answers reuse the previous answer, exactly as metrics.py scores them."""
    out = []
    for p in preds:
        out.append(out[-1] if (p is None and out) else p)
    return out


def has_stopped(preds):
    c = carried(preds)
    return len(c) >= 3 and c[-1] == c[-2] == c[-3]


def _start_state(sample):
    """Turn a PoT record into a CRITIC record: pred/report become per-round lists."""
    s = dict(sample)
    s["code"] = list(s["code"])
    s["report"] = s["report"] if isinstance(s["report"], list) else [s["report"]]
    s["pred"] = s["pred"] if isinstance(s["pred"], list) else [s["pred"]]
    s["critiques"] = []
    s["corrected"] = []                    # per round: did the model propose different code?
    s["stopped_at"] = None
    s["examples_dropped"] = []             # per round: how many few-shot examples were removed
    s["examples_dropped_which"] = []       # per round: which ones (1-based example numbers)
    s.setdefault("tokens", 0)
    s.setdefault("tool_calls", 1)
    return s


def build_context(s, use_tool):
    """Same text as the original critic.py, with the table first for TabMWP."""
    base_idx = len(s["pred"]) - 1
    while base_idx > 0 and s["pred"][base_idx] is None:
        base_idx -= 1
    previous_code = remove_comment(s["code"][base_idx])
    context = question_block(s, for_critic=True)
    context += f"```python\n{previous_code}\n```\n"
    if use_tool:
        context += f"Execution: {s['report'][base_idx]}\n"
        context += f"Output: answer = {floatify_ans(s['pred'][base_idx])}\n"
    context += "\nWhat's the problem with the above code?\n\n"
    return context, base_idx


def _gen(llm, prompts, max_new_tokens, temperature, stop):
    if hasattr(llm, "generate_batch"):
        return llm.generate_batch(prompts, max_new_tokens=max_new_tokens, temperature=temperature, stop=stop)
    return [llm.generate(p, max_new_tokens=max_new_tokens, temperature=temperature, stop=stop) for p in prompts]


def critic_batch(llm, prompt, samples, use_tool=True, max_iter=4, temperature=0.5, early_stop=False,
                 keep=(), gate=None):
    """Run CRITIC on a list of PoT records, all rounds of a batch together.

    gate (Phase 5, optional): an object with decide(s, old, new) -> (accept, conf_old, conf_new, rule),
    where old/new are (code, report, pred). It is asked only when the model proposed different code.
    A rejected change repeats the old answer, so two rejections in a row trigger the normal stop rule.
    gate=None is plain CRITIC (Phase 4), unchanged.
    """
    states = [_start_state(s) for s in samples]
    if gate is not None:
        for s in states:
            s["accepted"] = []             # per gated change (not 'same_answer'): kept or not
            s["gate_log"] = []             # per gate call: rule, both confidences, proposed answer
    for itr in range(1, max_iter + 1):
        active = [s for s in states if s["stopped_at"] is None]
        if not active:
            break
        ctx = [build_context(s, use_tool) for s in active]

        # 1. critique the latest program
        fitted = [fit_prompt(llm, prompt, c, CRITIQUE_TOKENS, keep) for c, _ in ctx]
        critiques = _gen(llm, [p for p, _ in fitted], CRITIQUE_TOKENS, temperature, STOP_CRITIQUE)
        code_prompts = []
        for s, (c, _), (_, d1), (crit, n_in, n_out) in zip(active, ctx, fitted, critiques):
            s["tokens"] += n_in + n_out
            if crit and not crit.endswith("\n"):
                crit += "\n"
            s["critiques"].append(crit)
            p, d2 = fit_prompt(llm, prompt, c + crit + "Here's a better solution:\n```python\n", CODE_TOKENS, keep)
            code_prompts.append(p)
            which = sorted(set(d1) | set(d2))
            s["examples_dropped"].append(len(which))
            s["examples_dropped_which"].append(which)

        # 2. write a new program and run it
        codes = _gen(llm, code_prompts, CODE_TOKENS, temperature, STOP_CODE)
        for s, (_, base_idx), (code, n_in, n_out) in zip(active, ctx, codes):
            s["tokens"] += n_in + n_out
            code = code.strip()
            pred, report = safe_execute(code)
            s["tool_calls"] += 1
            pred = floatify_ans(pred)
            corrected = code != s["code"][base_idx].strip()
            old = (s["code"][base_idx], s["report"][base_idx], s["pred"][base_idx])
            if not corrected:                                    # no correction proposed
                code, report, pred = old
            elif gate is not None:                               # Phase 5: keep or change?
                accept, c_old, c_new, rule = gate.decide(s, old, (code, report, pred))
                if rule != "same_answer":
                    s["accepted"].append(accept)
                s["gate_log"].append({"iter": itr, "rule": rule, "conf_old": c_old, "conf_new": c_new,
                                      "proposed_pred": pred, "accepted": accept})
                if not accept:
                    code, report, pred = old                     # keep the previous answer
            s["code"].append(code); s["report"].append(report); s["pred"].append(pred)
            s["corrected"].append(corrected)
            if early_stop and has_stopped(s["pred"]):
                s["stopped_at"] = itr

    for s in states:                      # fill skipped rounds so every record has max_iter + 1 answers
        last = carried(s["pred"])[-1]
        while len(s["pred"]) < max_iter + 1:
            s["code"].append(s["code"][-1]); s["report"].append(s["report"][-1]); s["pred"].append(last)
    return states


def run_critic(llm, dataset_name, pot_file, out_path, use_tool=True, max_iter=4, temperature=0.5,
               batch_size=4, early_stop=False, n=-1, gate=None):
    """Read Phase 3 PoT records, run CRITIC, append one record per question to out_path."""
    critic_type = "critic" if use_tool else "critic_no-tool"
    prompt = load_prompt(dataset_name, critic_type)
    with open(pot_file, encoding="utf-8") as f:
        samples = [json.loads(l) for l in f if l.strip()]
    if n > 0:
        samples = samples[:n]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = load_done(out_path)
    todo = [s for s in samples if s["id"] not in done]
    if done:
        print(f"Resuming: {len(done)} already in {out_path}, {len(todo)} to go")

    with open(out_path, "a", encoding="utf-8") as writer, \
            tqdm(total=len(todo), desc=f"{dataset_name}-{critic_type}{'' if gate is None else '+gate'}") as bar:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            t0 = time.time()
            results = critic_batch(llm, prompt, batch, use_tool, max_iter, temperature, early_stop,
                                   keep=KEEP_EXAMPLES.get(dataset_name, ()), gate=gate)
            per_question = (time.time() - t0) / len(batch)
            for r in results:
                r["latency_s"] = round(r.get("latency_s", 0) + per_question, 2)   # PoT time + CRITIC time
                r.pop("is_correct", None)             # Phase 3 field; use is_correct_initial
                r["critic_type"] = critic_type if gate is None else "critic_gate"
                if gate is not None:
                    r["gate_margin"] = getattr(gate, "accept_margin", None)
                r["is_correct_initial"] = answers_match(r["pred"][0], r["gt"], dataset_name)
                writer.write(json.dumps(r) + "\n")
            writer.flush()
            bar.update(len(batch))
    print("saved", out_path)
    return out_path

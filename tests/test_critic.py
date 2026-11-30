"""Phase 4 tests (Member 1): the CRITIC loop, without a GPU.
ScriptedLLM answers each question with a fixed list of programs, one per round.
Run from the repo root:  python -m pytest tests -q
"""
import json

from scripts.summarize_critic import summarize
from src.evaluation.metrics import per_iteration_correct
from src.methods.critic import critic_batch, has_stopped, run_critic
from src.methods.prompts import load_prompt

PROMPT = load_prompt("gsm8k", "critic")
PROMPT_NO_TOOL = load_prompt("gsm8k", "critic_no-tool")


class ScriptedLLM:
    """codes[question_word] = programs returned in rounds 1, 2, 3, ... for that question."""
    def __init__(self, codes):
        self.codes, self.round = codes, {k: 0 for k in codes}
        self.critique_prompts, self.batch_sizes = [], []

    def _key(self, prompt):
        last_q = prompt.rsplit("Question: ", 1)[-1]
        return next(k for k in self.codes if k in last_q)

    def generate_batch(self, prompts, max_new_tokens=400, temperature=0.0, stop=None):
        self.batch_sizes.append(len(prompts))
        out = []
        for p in prompts:
            k = self._key(p)
            if p.endswith("What's the problem with the above code?\n\n"):
                self.critique_prompts.append(p)
                out.append(("The calculation is wrong.", 100, 5))
            else:
                code = self.codes[k][min(self.round[k], len(self.codes[k]) - 1)]
                self.round[k] += 1
                out.append((code, 100, 10))
        return out


def pot(qid, word, code, pred, gt, report="Done"):
    return {"id": qid, "question": f"How many {word} are there?", "gt": gt, "table": None,
            "table_title": None, "code": [code], "report": report, "pred": pred,
            "tokens": 50, "tool_calls": 1, "latency_s": 1.0, "is_correct": pred == gt}


def test_prompt_matches_original_format_with_tool_feedback():
    llm = ScriptedLLM({"apples": ["answer = 12"]})
    critic_batch(llm, PROMPT, [pot("gsm8k_1", "apples", "answer = 3 + 4", 7.0, 12.0)], max_iter=1)
    tail = llm.critique_prompts[0].rsplit("Question: ", 1)[-1]
    assert tail == ("How many apples are there?\n```python\nanswer = 3 + 4\n```\n"
                    "Execution: Done\nOutput: answer = 7.0\n\nWhat's the problem with the above code?\n\n")


def test_no_tool_hides_execution_feedback():
    llm = ScriptedLLM({"apples": ["answer = 12"]})
    critic_batch(llm, PROMPT_NO_TOOL, [pot("gsm8k_1", "apples", "answer = 3 + 4", 7.0, 12.0)],
                 use_tool=False, max_iter=1)
    tail = llm.critique_prompts[0].rsplit("Question: ", 1)[-1]
    assert "Execution:" not in tail and "Output:" not in tail


def test_fixes_answer_and_stops_early():
    llm = ScriptedLLM({"apples": ["answer = 3 * 4"]})
    [r] = critic_batch(llm, PROMPT, [pot("gsm8k_1", "apples", "answer = 3 + 4", 7.0, 12.0)])
    assert r["pred"] == [7.0, 12.0, 12.0, 12.0, 12.0]
    assert r["stopped_at"] == 3 and len(r["corrected"]) == 3          # round 4 skipped
    assert r["corrected"] == [True, False, False]                     # same code again = no correction
    assert per_iteration_correct(r) == [False, True, True, True, True]


def test_early_stop_gives_same_critic_score_as_full_run():
    scripts = {"apples": ["answer = 3 * 4"], "pears": ["answer = 5", "answer = 6", "answer = 6"]}
    rows = [pot("gsm8k_1", "apples", "answer = 3 + 4", 7.0, 12.0), pot("gsm8k_2", "pears", "answer = 9", 9.0, 9.0)]
    early = critic_batch(ScriptedLLM(scripts), PROMPT, [dict(r) for r in rows], early_stop=True)
    full = critic_batch(ScriptedLLM(scripts), PROMPT, [dict(r) for r in rows], early_stop=False)
    assert [per_iteration_correct(r) for r in early] == [per_iteration_correct(r) for r in full]


def test_crash_is_skipped_when_choosing_what_to_criticise():
    llm = ScriptedLLM({"apples": ["answer = x", "answer = 12"]})   # round 1 crashes (NameError)
    [r] = critic_batch(llm, PROMPT, [pot("gsm8k_1", "apples", "answer = 3 + 4", 7.0, 12.0)], max_iter=2)
    assert r["pred"][1] is None and r["report"][1].startswith("NameError")
    assert "answer = 3 + 4" in llm.critique_prompts[1].rsplit("Question: ", 1)[-1]   # round 2 criticises round 0
    assert r["pred"][2] == 12.0


def test_regression_is_counted():
    llm = ScriptedLLM({"apples": ["answer = 13"]})                 # breaks a correct answer
    [r] = critic_batch(llm, PROMPT, [pot("gsm8k_1", "apples", "answer = 3 * 4", 12.0, 12.0)])
    s = summarize([r])
    assert s["right_to_wrong"] == 1 and s["regression_rate"] == 100.0


def test_batch_shrinks_as_questions_stop():
    scripts = {"apples": ["answer = 12"], "pears": ["answer = 1", "answer = 2", "answer = 3", "answer = 4"]}
    llm = ScriptedLLM(scripts)
    critic_batch(llm, PROMPT, [pot("gsm8k_1", "apples", "answer = 7", 7.0, 12.0),
                               pot("gsm8k_2", "pears", "answer = 0", 0.0, 4.0)])
    # rounds 1-3: both questions (critique + code calls); round 4: only pears
    assert llm.batch_sizes == [2, 2, 2, 2, 2, 2, 1, 1]


def test_run_critic_writes_and_resumes(tmp_path):
    pot_file, out = tmp_path / "pot.jsonl", tmp_path / "critic.jsonl"
    words = ["apples", "pears", "plums", "figs", "kiwis"]
    with open(pot_file, "w") as f:
        for i, w in enumerate(words):
            f.write(json.dumps(pot(f"gsm8k_{i}", w, "answer = 1", 1.0, 2.0)) + "\n")
    run_critic(ScriptedLLM({w: ["answer = 2"] for w in words}), "gsm8k", str(pot_file), str(out), n=3, batch_size=2)
    llm = ScriptedLLM({w: ["answer = 2"] for w in words})
    run_critic(llm, "gsm8k", str(pot_file), str(out), batch_size=2)
    rows = [json.loads(l) for l in open(out)]
    assert [r["id"] for r in rows] == [f"gsm8k_{i}" for i in range(5)]
    assert all(r["pred"] == [1.0, 2.0, 2.0, 2.0, 2.0] for r in rows)
    assert all(k in rows[0] for k in ("critiques", "corrected", "is_correct_initial", "latency_s"))
    assert len(llm.critique_prompts) == 2 * 3            # only the 2 new questions, 3 rounds each
    assert summarize(rows)["final_accuracy"] == 100.0


def test_has_stopped_uses_carried_answers():
    assert has_stopped([5.0, None, 5.0])                   # None counts as the previous answer
    assert not has_stopped([5.0, 6.0, 6.0])

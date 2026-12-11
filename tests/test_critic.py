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
    [r] = critic_batch(llm, PROMPT, [pot("gsm8k_1", "apples", "answer = 3 + 4", 7.0, 12.0)], early_stop=True)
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
                               pot("gsm8k_2", "pears", "answer = 0", 0.0, 4.0)], early_stop=True)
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
    assert len(llm.critique_prompts) == 2 * 4            # only the 2 new questions, all 4 rounds each
    assert summarize(rows)["final_accuracy"] == 100.0


def test_has_stopped_uses_carried_answers():
    assert has_stopped([5.0, None, 5.0])                   # None counts as the previous answer
    assert not has_stopped([5.0, 6.0, 6.0])


class CharCounter:
    """Fake tokenizer: 1 token per 4 characters."""
    def count_tokens(self, text):
        return len(text) // 4


def test_fit_prompt_keeps_prompt_when_it_fits():
    from src.methods.critic import fit_prompt
    text, dropped = fit_prompt(CharCounter(), PROMPT, "Question: short\n", 500)
    assert dropped == [] and text == PROMPT + "Question: short\n"


def test_fit_prompt_never_drops_the_correct_program_example():
    from src.methods.critic import KEEP_EXAMPLES, fit_prompt
    long_rest = "Question: " + "x" * 6000 + "\n"            # ~1,500 fake tokens of question and code
    text, dropped = fit_prompt(CharCounter(), PROMPT, long_rest, 500, keep=KEEP_EXAMPLES["gsm8k"])
    assert dropped and 1 not in dropped
    assert dropped[0] == 4 or 4 in dropped                   # Tommy (longest wrong example) goes first
    assert "Janet hires six employees" in text               # example 1 (correct program) is kept
    assert CharCounter().count_tokens(text) + 500 <= 4096
    assert text.startswith("Question: ") and text.endswith(long_rest)


def test_fit_prompt_drops_longest_first_and_keeps_order():
    from src.methods.critic import fit_prompt, split_examples
    examples, sep = split_examples(PROMPT)
    over = 300                                                # too long by ~300 fake tokens
    rest_tokens = 4096 - 500 - CharCounter().count_tokens(PROMPT) + over
    rest = "Question: " + "y" * (4 * rest_tokens) + "\n"
    text, dropped = fit_prompt(CharCounter(), PROMPT, rest, 500, keep=(1,))
    assert dropped == [4]                                     # one drop of the longest wrong example is enough
    assert text == sep.join(examples[:3]) + sep + rest        # examples 1-3 in their original order


def test_svamp_keeps_both_no_problem_examples():
    from src.methods.critic import KEEP_EXAMPLES, fit_prompt
    svamp = load_prompt("svamp", "critic")
    rest = "Question: " + "z" * 12000 + "\n"
    text, dropped = fit_prompt(CharCounter(), svamp, rest, 500, keep=KEEP_EXAMPLES["svamp"])
    assert 2 not in dropped and 4 not in dropped or len(dropped) == 3


def test_trimming_is_recorded_per_round():
    class CountingLLM(ScriptedLLM, CharCounter):
        pass
    llm = CountingLLM({"apples": ["answer = 12"]})
    long_q = pot("gsm8k_1", "apples" + " z" * 3000, "answer = 7", 7.0, 12.0)   # very long question
    [r] = critic_batch(llm, PROMPT, [long_q])
    assert len(r["examples_dropped"]) == len(r["corrected"]) and all(d >= 1 for d in r["examples_dropped"])
    assert summarize([r])["rounds_with_trimmed_prompt_%"] == 100.0


# ---- Phase 5: the gate inside the loop ----
class FakeGate:
    """Rule 'same_answer' when the answer does not change, else accept only answers in `good`."""
    def __init__(self, good=()):
        self.good, self.calls = set(good), 0

    def decide(self, s, old, new):
        self.calls += 1
        if new[2] == old[2]:
            return True, 0.5, 0.5, "same_answer"
        ok = new[2] in self.good
        return ok, 0.4, (0.9 if ok else 0.1), "margin"


def test_gate_rejection_keeps_old_answer_and_triggers_stop():
    llm = ScriptedLLM({"apples": ["answer = 13", "answer = 14"]})   # both would break a right answer
    gate = FakeGate()
    [r] = critic_batch(llm, PROMPT, [pot("gsm8k_1", "apples", "answer = 3 * 4", 12.0, 12.0)],
                       early_stop=True, gate=gate)
    assert r["pred"] == [12.0, 12.0, 12.0, 12.0, 12.0]
    assert r["stopped_at"] == 2 and r["accepted"] == [False, False]   # two rejections = normal stop
    assert [g["proposed_pred"] for g in r["gate_log"]] == [13.0, 14.0]
    assert r["code"][1] == r["code"][2] == "answer = 3 * 4"


def test_gate_accepts_good_change_and_skips_same_answer_in_accepted():
    llm = ScriptedLLM({"apples": ["answer = 12", "answer = 6 * 2", "answer = 6 * 2"]})
    [r] = critic_batch(llm, PROMPT, [pot("gsm8k_1", "apples", "answer = 3 + 4", 7.0, 12.0)],
                       max_iter=3, gate=FakeGate(good={12.0}))
    assert r["pred"] == [7.0, 12.0, 12.0, 12.0]
    assert r["accepted"] == [True]                                    # round 2 is 'same_answer'
    assert [g["rule"] for g in r["gate_log"]] == ["margin", "same_answer"]   # round 3: same code, no gate call
    assert r["gate_log"][0] == {"iter": 1, "rule": "margin", "conf_old": 0.4, "conf_new": 0.9,
                                "proposed_pred": 12.0, "accepted": True}


def test_real_confidence_gate_in_run_critic(tmp_path):
    from src.methods.confidence_gate import ConfidenceGate

    class RatingLLM(ScriptedLLM):
        """Rates the program shown last in the prompt: 'answer = 12' sure-right, anything else sure-wrong."""
        def option_logprobs(self, prompt, options):
            code = prompt.rsplit("```python\n", 1)[-1]
            good = code.startswith("answer = 12")
            return {"A": 0.0 if good else -50.0, "B": -50.0, "C": -50.0, "D": -50.0 if good else 0.0}

    pot_file, out = tmp_path / "pot.jsonl", tmp_path / "gate.jsonl"
    with open(pot_file, "w") as f:
        f.write(json.dumps(pot("gsm8k_1", "apples", "answer = 12", 12.0, 12.0)) + "\n")   # right, then
        f.write(json.dumps(pot("gsm8k_2", "pears", "answer = 7", 7.0, 12.0)) + "\n")      # wrong at start
    llm = RatingLLM({"apples": ["answer = 13"], "pears": ["answer = 12"]})
    run_critic(llm, "gsm8k", str(pot_file), str(out), gate=ConfidenceGate(llm, accept_margin=0.1, few_shot=""))
    apples, pears = [json.loads(l) for l in open(out)]
    assert apples["pred"] == [12.0] * 5 and not any(apples["accepted"])    # the break is rejected every round
    assert pears["pred"] == [7.0] + [12.0] * 4 and pears["accepted"] == [True]
    assert apples["critic_type"] == "critic_gate" and apples["gate_margin"] == 0.1
    s = summarize([apples, pears])
    assert s["right_to_wrong"] == 0 and s["gate_accepted"] == 1 and s["gate_rejected"] == 4


def test_no_gate_records_have_no_gate_fields():
    llm = ScriptedLLM({"apples": ["answer = 12"]})
    [r] = critic_batch(llm, PROMPT, [pot("gsm8k_1", "apples", "answer = 7", 7.0, 12.0)], max_iter=1)
    assert "gate_log" not in r and "accepted" not in r


# ---- CRITIC / CRITIC* exactly as the repo's evaluate.py ----
from src.evaluation.critic_eval import get_metrics, score_sample


def test_default_runs_all_four_rounds_like_the_repo():
    llm = ScriptedLLM({"apples": ["answer = 3 * 4"]})
    [r] = critic_batch(llm, PROMPT, [pot("gsm8k_1", "apples", "answer = 3 + 4", 7.0, 12.0)])
    assert r["stopped_at"] is None and len(r["corrected"]) == 4 and len(llm.critique_prompts) == 4


def test_critic_stop_rule_matches_repo():
    # answers 5, 7, 7, 7, 5 with gold 5: stop at round 3 (7 three times) -> wrong from round 1 on
    assert score_sample({"id": "gsm8k_0", "pred": [5, 7, 7, 7, 5], "gt": 5}) == [True, False, False, False, False]
    # a crash (None) reuses the previous answer, so 6, None, 6 counts as three 6s
    assert score_sample({"id": "gsm8k_0", "pred": [6, None, 6, 8, 8], "gt": 8}) == [False] * 5


def test_oracle_uses_later_rounds_like_the_repo():
    # wrong, wrong, wrong, then right in round 3: CRITIC stops at round 2, CRITIC* finds round 3
    s = {"id": "gsm8k_0", "pred": [4, 4, 4, 9, 9], "gt": 9}
    assert score_sample(s) == [False] * 5
    assert score_sample(s, oracle=True) == [False, False, False, True, True]


def test_get_metrics_is_percent_correct_per_round():
    rows = [{"id": "gsm8k_0", "pred": [1, 2, 2, 2, 2], "gt": 2.0},
            {"id": "gsm8k_1", "pred": [3, 3, 3, 3, 3], "gt": 3.0}]
    assert get_metrics(rows) == [50.0, 100.0, 100.0, 100.0, 100.0]


def test_critic_eval_agrees_with_member2_metrics():
    from src.evaluation.metrics import per_iteration_correct
    rows = [{"id": "gsm8k_0", "pred": p, "gt": 5.0} for p in
            ([5, 7, 7, 7, 5], [1, None, 5, 5, 5], [5, 5, 5, 5, 5], [2, 3, 4, 5, 6])]
    for r in rows:
        assert score_sample(r) == per_iteration_correct(r)
        assert score_sample(r, oracle=True) == per_iteration_correct(r, oracle=True)

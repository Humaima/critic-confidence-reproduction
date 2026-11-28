"""Phase 3 tests (Member 1): Python tool, prompt building, baselines.
Runs without a GPU: FakeLLM returns fixed text instead of LLaMA-2.
Run from the repo root:  python -m pytest tests -q
"""
import json

from src.data.dataset_loader import load_dataset
from src.methods.baselines import run_baseline
from src.methods.prompts import build_initial_prompt
from src.tools.python_interpreter import safe_execute


class FakeLLM:
    def __init__(self, text):
        self.text, self.prompts = text, []

    def generate(self, prompt, max_new_tokens=400, temperature=0.0, stop=None):
        self.prompts.append(prompt)
        return self.text, 100, 10


def test_interpreter_ok_error_timeout():
    assert safe_execute("a = 2\nb = 3\nanswer = a * b") == (6, "Done")
    ans, report = safe_execute("answer = x + 1")
    assert ans is None and report.startswith("NameError")
    assert safe_execute("while True:\n    pass")[1] == "TimeoutError: execution timeout"


def test_pot_prompt_format_all_datasets():
    for name, tail in [("gsm8k", "# Python code, return answer\n"),
                       ("svamp", "# Python code, return answer\n"),
                       ("tabmwp", "# Python Code, return answer\n")]:
        q = load_dataset(name, "test", n=1)[0]
        p = build_initial_prompt(name, "pot", q)
        assert p.endswith(f"Question: {q['question']}\n" + tail), name
        if name == "tabmwp":
            assert q["table"] in p and "Read the following table regarding" in p


def test_direct_prompt_ends_with_answer():
    q = load_dataset("gsm8k", "test", n=1)[0]
    assert build_initial_prompt("gsm8k", "direct", q).endswith("Answer: ")


def test_run_baseline_pot_writes_records(tmp_path):
    samples = load_dataset("gsm8k", "test", n=3)
    out = run_baseline(FakeLLM("answer = 18"), "gsm8k", samples, "pot", out_path=str(tmp_path / "pot.jsonl"))
    rows = [json.loads(l) for l in open(out)]
    assert len(rows) == 3
    assert all(r["report"] == "Done" and r["pred"] == 18.0 and isinstance(r["code"], list) for r in rows)


def test_run_baseline_direct_parses_last_number(tmp_path):
    samples = load_dataset("svamp", "test", n=2)
    out = run_baseline(FakeLLM("so the answer is 1,250."), "svamp", samples, "direct",
                       out_path=str(tmp_path / "direct.jsonl"))
    assert all(json.loads(l)["pred"] == 1250.0 for l in open(out))

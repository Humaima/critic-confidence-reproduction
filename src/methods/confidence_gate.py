"""Confidence estimator and acceptance gate for CRITIC corrections.

Scores each proposed revision using the LLM's log-probabilities over four
rating options (A: absolutely correct, B: probably correct, C: probably
wrong, D: absolutely wrong). Weighted expected score -> confidence in [0, 1].
The gate keeps a revision only when its confidence clearly beats the previous
answer's.

Phase 5, Member 2. Plugged into the CRITIC loop by Member 1 (Step 5.3): critic_batch(..., gate=...)
in src/methods/critic.py, and `--method critic_gate --margin M` in scripts/run_experiment.py.
"""
import math

from src.evaluation.answer_parser import floatify_ans, remove_comment
from src.methods.prompts import question_block

WEIGHTS = {"A": 4, "B": 3, "C": 2, "D": 1}
OPTION_LABELS = ["A", "B", "C", "D"]

QUESTION_LINE = (
    "Is the answer correct? "
    "(A) absolutely correct (B) probably correct (C) probably wrong (D) absolutely wrong\n"
    "In summary, the proposed answer should be: ("
)

CONFIDENCE_PROMPT_PATH = "prompts/confidence/default.md"

# Second estimator (Phase 5 improvement): a plain yes/no question. Confidence = P(yes) / (P(yes) + P(no)).
YESNO_LINE = (
    "Is the answer correct? (A) yes (B) no\n"
    "In summary, the proposed answer is: ("
)

# estimator name -> (question line, option letters, default few-shot file)
ESTIMATORS = {
    "options": (QUESTION_LINE, OPTION_LABELS, CONFIDENCE_PROMPT_PATH),
    "yesno": (YESNO_LINE, ["A", "B"], "prompts/confidence/yesno.md"),
}


def confidence_from_logprobs(logprobs):
    """Weighted expected score over the 4 options, normalized to [0, 1]."""
    probs = {k: math.exp(v) for k, v in logprobs.items()}
    total = sum(probs.values())
    if total == 0:
        return 0.0
    score = sum(WEIGHTS[k] * p for k, p in probs.items()) / total
    return (score - 1) / 3


def confidence_from_yesno(logprobs):
    """P(A = yes) normalised over the two options, in [0, 1]."""
    p_yes, p_no = math.exp(logprobs["A"]), math.exp(logprobs["B"])
    return p_yes / (p_yes + p_no) if p_yes + p_no > 0 else 0.5


def load_few_shot(path=CONFIDENCE_PROMPT_PATH):
    with open(path, encoding="utf-8") as f:
        return f.read().rstrip() + "\n\n"


class ConfidenceGate:
    def __init__(self, llm, accept_margin=0.0, skip_threshold=None, few_shot=None,
                 estimator="options", prompt_path=None):
        if estimator not in ESTIMATORS:
            raise ValueError(f"unknown estimator {estimator!r}, choose from {list(ESTIMATORS)}")
        self.llm = llm
        self.accept_margin = accept_margin
        self.skip_threshold = skip_threshold
        self.estimator = estimator
        self.question_line, self.labels, default_path = ESTIMATORS[estimator]
        self.few_shot = few_shot if few_shot is not None else load_few_shot(prompt_path or default_path)
        self.last_logprobs = None   # raw option log-probs of the last call (saved by score_confidence)

    def confidence(self, sample, code, report, pred):
        prompt = (
            self.few_shot
            + question_block(sample, for_critic=True)
            + f"```python\n{remove_comment(code)}\n```\n"
            + f"Execution: {report}\n"
            + f"Output: answer = {floatify_ans(pred)}\n"
            + self.question_line
        )
        logprobs = self.llm.option_logprobs(prompt, self.labels)
        self.last_logprobs = {k: round(v, 4) for k, v in logprobs.items()}
        if self.estimator == "yesno":
            return confidence_from_yesno(logprobs)
        return confidence_from_logprobs(logprobs)

    def should_skip(self, sample, code, report, pred):
        """Optional pre-gate: True if the initial answer is confident enough."""
        if self.skip_threshold is None:
            return False
        return self.confidence(sample, code, report, pred) >= self.skip_threshold

    def decide(self, sample, old, new):
        """Return (accept, conf_old, conf_new, rule).

        Rule 1: new revision crashed -> reject.
        Rule 2: revision fixes a crash -> accept.
        Rule 3: same answer as before -> accept (no-op).
        Rule 4: new must clearly beat old by accept_margin.
        """
        old_code, old_report, old_pred = old
        new_code, new_report, new_pred = new

        if new_pred is None or new_report != "Done":
            return False, None, None, "revision_crashed"
        if old_pred is None or old_report != "Done":
            return True, None, None, "revision_fixed_crash"
        if new_pred == old_pred:
            return True, None, None, "same_answer"

        conf_new = self.confidence(sample, new_code, new_report, new_pred)
        conf_old = self.confidence(sample, old_code, old_report, old_pred)
        accept = (conf_new - conf_old) >= self.accept_margin
        return accept, conf_old, conf_new, "margin"
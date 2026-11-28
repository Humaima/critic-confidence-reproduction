"""Prompt building (Phase 3, Member 1).

The few-shot prompts in prompts/<dataset>/*.md are copied unchanged from
microsoft/ProphetNet/CRITIC/prompts. This file only adds the test question
in exactly the format those examples use.
"""
import os

PROMPT_DIR = "prompts"


def load_prompt(dataset: str, prompt_type: str) -> str:
    """prompt_type in {direct, pot, critic, critic_no-tool}. Same as the repo's load_prompt."""
    path = os.path.join(PROMPT_DIR, dataset, f"{prompt_type}.md")
    with open(path, encoding="utf-8") as f:
        return f.read().strip() + "\n\n"


def question_block(sample: dict, for_critic: bool = False) -> str:
    """The 'Question: ...' part, with the table first for TabMWP."""
    if sample.get("table"):
        if for_critic:
            head = "Read the following table and then write Python code to answer a question:\n\n"
        else:
            head = f'Read the following table regarding "{sample["table_title"]}" and then write Python code to answer a question:\n\n'
        return head + sample["table"] + "\n\n" + f"Question: {sample['question']}\n"
    return f"Question: {sample['question']}\n"


def build_initial_prompt(dataset: str, prompt_type: str, sample: dict) -> str:
    prompt = load_prompt(dataset, prompt_type) + question_block(sample)
    if prompt_type == "pot":
        prompt += "# Python Code, return answer\n" if dataset == "tabmwp" else "# Python code, return answer\n"
    elif prompt_type == "direct":
        prompt += "Answer: "
    else:
        raise ValueError(prompt_type)
    return prompt

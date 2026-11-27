"""LLM wrapper that replaces the repo's OpenAI call (src/llms/api.py) (Phase 1, Member 1).

Two things every method needs:
  llm.generate(prompt, max_new_tokens, temperature, stop) -> (text, n_in, n_out)
  llm.option_logprobs(prompt, ["A", "B", "C", "D"])        -> {"A": logp, ...}  (for the confidence gate)
"""
import torch

MAX_CONTEXT = 4096  # LLaMA-2 context length


class HFModel:
    def __init__(self, model, tokenizer, seed: int = 0):
        self.model, self.tok = model, tokenizer
        torch.manual_seed(seed)  # once per run, so sampled corrections are reproducible

    def _truncate_at_stop(self, text, stop):
        cut = len(text)
        for s in stop or []:
            i = text.find(s)
            if i != -1:
                cut = min(cut, i)
        return text[:cut]

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 400, temperature: float = 0.0, stop=None):
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        n_in = enc.input_ids.shape[1]
        if n_in + max_new_tokens > MAX_CONTEXT:
            print(f"WARNING: prompt is {n_in} tokens; {n_in + max_new_tokens} > {MAX_CONTEXT}")
            max_new_tokens = max(MAX_CONTEXT - n_in, 16)
        gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.eos_token_id)
        if temperature and temperature > 0:   # CRITIC corrections: sampling, T = 0.5
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=1.0)
        else:                                 # initial answers: greedy
            gen_kwargs.update(do_sample=False)
        if stop:                              # stop early on stop strings (transformers >= 4.39)
            gen_kwargs.update(stop_strings=stop, tokenizer=self.tok)
        out = self.model.generate(**enc, **gen_kwargs)
        new_ids = out[0, n_in:]
        text = self.tok.decode(new_ids, skip_special_tokens=True)
        return self._truncate_at_stop(text, stop), n_in, int(new_ids.shape[0])

    @torch.no_grad()
    def option_logprobs(self, prompt: str, options):
        """Log-probability of each option string as the continuation of `prompt`."""
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        logits = self.model(**enc).logits[0, -1]
        logp = torch.log_softmax(logits.float(), dim=-1)
        result = {}
        for opt in options:
            # id of the option's first token when it directly follows the prompt
            ids = self.tok(prompt + opt, add_special_tokens=True).input_ids
            tok_id = ids[enc.input_ids.shape[1]] if len(ids) > enc.input_ids.shape[1] else ids[-1]
            result[opt] = float(logp[tok_id])
        return result

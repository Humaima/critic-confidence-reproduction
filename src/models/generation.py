"""LLM wrapper that replaces the repo's OpenAI call (src/llms/api.py) (Phase 1, Member 1).

What every method needs:
  llm.generate(prompt, max_new_tokens, temperature, stop)          -> (text, n_in, n_out)
  llm.generate_batch(prompts, max_new_tokens, temperature, stop)   -> [(text, n_in, n_out), ...]
  llm.option_logprobs(prompt, ["A", "B", "C", "D"])                -> {"A": logp, ...}  (Phase 5)

generate_batch runs several prompts in one forward pass (left padding), which is
several times faster on a T4. If a batch does not fit in GPU memory it is split
in half automatically, so a too-large batch_size slows down but never crashes.
"""
import torch

MAX_CONTEXT = 4096  # LLaMA-2 context length


class HFModel:
    def __init__(self, model, tokenizer, seed: int = 0):
        self.model, self.tok = model, tokenizer
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.unk_token
        self.tok.padding_side = "left"
        torch.manual_seed(seed)  # once per run, so sampled corrections are reproducible

    @staticmethod
    def _truncate_at_stop(text, stop):
        cut = len(text)
        for s in stop or []:
            i = text.find(s)
            if i != -1:
                cut = min(cut, i)
        return text[:cut]

    def generate(self, prompt: str, max_new_tokens: int = 400, temperature: float = 0.0, stop=None):
        """One prompt. Same output as before: (text, n_in, n_out)."""
        return self.generate_batch([prompt], max_new_tokens, temperature, stop)[0]

    def generate_batch(self, prompts, max_new_tokens: int = 400, temperature: float = 0.0, stop=None):
        try:
            return self._generate_batch(prompts, max_new_tokens, temperature, stop)
        except torch.cuda.OutOfMemoryError:
            if len(prompts) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(prompts) // 2
            print(f"OOM with batch {len(prompts)}: splitting into {half} + {len(prompts) - half}")
            return (self.generate_batch(prompts[:half], max_new_tokens, temperature, stop)
                    + self.generate_batch(prompts[half:], max_new_tokens, temperature, stop))

    @torch.no_grad()
    def _generate_batch(self, prompts, max_new_tokens, temperature, stop):
        enc = self.tok(list(prompts), return_tensors="pt", padding=True).to(self.model.device)
        n_in_each = enc.attention_mask.sum(dim=1).tolist()        # real (unpadded) prompt lengths
        width = enc.input_ids.shape[1]
        if width + max_new_tokens > MAX_CONTEXT:
            print(f"WARNING: longest prompt is {width} tokens; {width + max_new_tokens} > {MAX_CONTEXT}")
            max_new_tokens = max(MAX_CONTEXT - width, 16)

        gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
        if temperature and temperature > 0:   # CRITIC corrections: sampling, T = 0.5
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=1.0)
        else:                                 # initial answers: greedy
            gen_kwargs.update(do_sample=False)
        if stop:                              # each row stops at its stop string (transformers >= 4.39)
            gen_kwargs.update(stop_strings=stop, tokenizer=self.tok)

        out = self.model.generate(**enc, **gen_kwargs)
        results = []
        for i in range(len(prompts)):
            new_ids = out[i, width:]
            text = self._truncate_at_stop(self.tok.decode(new_ids, skip_special_tokens=True), stop)
            n_out = int((new_ids != self.tok.pad_token_id).sum())   # tokens this row generated
            results.append((text, int(n_in_each[i]), n_out))
        return results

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

"""Load LLaMA-2-7B (Phase 1, Member 1).

Before the first run:
  1. Accept the licence at https://huggingface.co/meta-llama/Llama-2-7b-hf
  2. Create a READ token at https://huggingface.co/settings/tokens
  3. In Colab: from huggingface_hub import login; login()   (paste the token)
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.utils import logging as hf_logging

MODEL_ID = "meta-llama/Llama-2-7b-hf"   # base model: CRITIC prompts are plain few-shot text


def load_model(model_id: str = MODEL_ID, load_in_4bit: bool = False):
    """fp16 needs ~14 GB GPU memory (A100/L4, or 2x T4 on Kaggle).
    On a single 15 GB T4 use load_in_4bit=True and record it as a reproduction deviation."""
    hf_logging.set_verbosity_error()          # FIX 1: no per-question warning spam

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"           # FIX 2: required for batched generation
    if tokenizer.pad_token is None:           # LLaMA-2 has no pad token
        tokenizer.pad_token = tokenizer.unk_token

    kwargs = {"device_map": "auto"}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    else:
        kwargs["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    # FIX 1: the checkpoint ships max_length=4096, which clashes with max_new_tokens
    model.generation_config.max_length = None
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer

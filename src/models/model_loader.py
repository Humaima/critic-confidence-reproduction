"""Load LLaMA-2-7B (Phase 1, Member 1).

Before the first run:
  1. Accept the licence at https://huggingface.co/meta-llama/Llama-2-7b-hf
  2. Create a READ token at https://huggingface.co/settings/tokens
  3. In Colab: from huggingface_hub import login; login()   (paste the token)
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "meta-llama/Llama-2-7b-hf"   # base model: CRITIC prompts are plain few-shot text


def load_model(model_id: str = MODEL_ID, load_in_4bit: bool = False):
    """fp16 needs ~14 GB GPU memory (A100/L4). On a 15 GB T4 use load_in_4bit=True
    and record it as a reproduction deviation."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    kwargs = {"device_map": "auto"}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    else:
        kwargs["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, tokenizer

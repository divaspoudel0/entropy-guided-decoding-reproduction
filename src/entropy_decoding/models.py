import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(model_id: str, device: str = "cuda", dtype=torch.bfloat16):
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    print(f"[model] hf_token_configured={hf_token is not None}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        token=hf_token,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def get_stop_token_ids(tokenizer):
    stop_ids = []
    if tokenizer.eos_token_id is not None:
        stop_ids.append(tokenizer.eos_token_id)
    if getattr(tokenizer, "additional_special_tokens_ids", None):
        for token_id in tokenizer.additional_special_tokens_ids:
            if token_id not in stop_ids:
                stop_ids.append(token_id)
    return stop_ids

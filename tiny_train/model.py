from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from tiny_train.config import TrainConfig


def load_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load tokenizer for {model_name!r}.") from exc
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(
    config: TrainConfig,
    device: torch.device,
    torch_dtype: torch.dtype,
) -> torch.nn.Module:
    try:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            dtype=torch_dtype,
            attn_implementation=config.attn_implementation,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load model {config.model_name!r}.") from exc
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad = config.full_finetune
    return model.to(device)


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

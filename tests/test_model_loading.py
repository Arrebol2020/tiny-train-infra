import torch

from tiny_train import model as model_lib
from tiny_train.config import TrainConfig


class DummyTokenizer:
    pad_token = None
    eos_token = "<eos>"
    eos_token_id = 0


class DummyCausalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = type("Config", (), {"use_cache": True})()
        self.linear = torch.nn.Linear(2, 2)

    def to(self, device):
        super().to(device)
        return self


def test_load_tokenizer_sets_pad_token(monkeypatch):
    tokenizer = DummyTokenizer()
    monkeypatch.setattr(
        model_lib.AutoTokenizer,
        "from_pretrained",
        lambda name, use_fast=True: tokenizer,
    )

    loaded = model_lib.load_tokenizer("Qwen/Qwen3-4B")

    assert loaded.pad_token == "<eos>"


def test_load_model_keeps_all_parameters_trainable(monkeypatch):
    dummy = DummyCausalLM()

    def fake_from_pretrained(model_name, dtype, attn_implementation):
        assert model_name == "Qwen/Qwen3-4B"
        assert dtype == torch.bfloat16
        assert attn_implementation == "eager"
        return dummy

    monkeypatch.setattr(
        model_lib.AutoModelForCausalLM,
        "from_pretrained",
        fake_from_pretrained,
    )
    config = TrainConfig()

    loaded = model_lib.load_model(config, torch.device("cpu"), torch_dtype=torch.bfloat16)

    assert loaded.config.use_cache is False
    assert all(parameter.requires_grad for parameter in loaded.parameters())

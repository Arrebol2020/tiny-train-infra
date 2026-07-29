import pytest
import torch

from tiny_train import utils


def test_require_cuda_raises_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is required"):
        utils.require_cuda()


def test_require_cuda_returns_cuda_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    device = utils.require_cuda()

    assert device == torch.device("cuda")


def test_resolve_dtype_maps_bf16_to_torch_dtype(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    assert utils.resolve_dtype("bf16", torch.device("cuda")) == torch.bfloat16

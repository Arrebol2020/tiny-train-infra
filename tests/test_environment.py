import pytest
import torch

import train


def test_require_cuda_raises_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is required"):
        train.require_cuda()


def test_require_cuda_returns_cuda_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    device = train.require_cuda()

    assert device == torch.device("cuda")

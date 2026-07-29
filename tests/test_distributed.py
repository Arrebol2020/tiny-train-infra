import torch

from tiny_train.distributed import distributed_context_from_env


def test_distributed_context_defaults_to_single_process(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)

    context = distributed_context_from_env(torch.device("cuda"))

    assert context.is_distributed is False
    assert context.rank == 0
    assert context.local_rank == 0
    assert context.world_size == 1
    assert context.device == torch.device("cuda")


def test_distributed_context_reads_torchrun_environment(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "2")

    context = distributed_context_from_env(torch.device("cuda:2"))

    assert context.is_distributed is True
    assert context.rank == 2
    assert context.local_rank == 2
    assert context.world_size == 4
    assert context.device == torch.device("cuda:2")

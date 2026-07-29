import torch
from pathlib import Path

from tiny_train.config import TrainConfig
from tiny_train.trainer import fit, timed_train_step, train_step


class TinyLM(torch.nn.Module):
    def __init__(self, vocab_size=16, width=8):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, width)
        self.output = torch.nn.Linear(width, vocab_size)

    def forward(self, input_ids, labels=None):
        logits = self.output(self.embedding(input_ids))
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
            )
        return type("Output", (), {"loss": loss, "logits": logits})()


def repeated_batch():
    return {
        "input_ids": torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]]),
        "labels": torch.tensor([[2, 3, 4, 5], [2, 3, 4, 5]]),
    }


def test_train_step_updates_at_least_one_parameter():
    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = [parameter.detach().clone() for parameter in model.parameters()]

    loss = train_step(model, repeated_batch(), optimizer, torch.device("cpu"))

    assert loss > 0
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.parameters())
    )


def test_timed_train_step_reports_phase_timings():
    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    result = timed_train_step(model, repeated_batch(), optimizer, torch.device("cpu"))

    assert result.loss > 0
    assert result.forward_seconds >= 0
    assert result.backward_seconds >= 0
    assert result.optimizer_seconds >= 0


def test_fit_collects_loss_and_token_metrics():
    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    config = TrainConfig(
        sequence_length=4,
        steps=3,
        micro_batch_size=2,
        max_tokens=32,
        log_every=0,
    )
    result = fit(model, [repeated_batch()], optimizer, torch.device("cpu"), config)

    assert len(result.losses) == 3
    assert len(result.step_metrics) == 3
    assert result.total_tokens == 24
    assert result.elapsed_seconds >= 0
    assert result.step_metrics[0].forward_seconds >= 0
    assert result.step_metrics[0].backward_seconds >= 0
    assert result.step_metrics[0].optimizer_seconds >= 0


def test_fit_can_scale_token_count_for_distributed_world_size():
    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    config = TrainConfig(
        sequence_length=4,
        steps=2,
        micro_batch_size=2,
        max_tokens=32,
        log_every=0,
    )

    result = fit(
        model,
        [repeated_batch()],
        optimizer,
        torch.device("cpu"),
        config,
        tokens_per_step_multiplier=4,
    )

    assert result.total_tokens == 64
    assert result.step_metrics[0].tokens == 32


def test_fit_can_write_cpu_profiler_trace(tmp_path):
    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    config = TrainConfig(
        sequence_length=4,
        steps=1,
        micro_batch_size=2,
        max_tokens=32,
        log_every=0,
        profile=True,
        profile_dir=str(tmp_path),
    )

    result = fit(model, [repeated_batch()], optimizer, torch.device("cpu"), config)

    assert result.profile_trace_path is not None
    assert Path(result.profile_trace_path).exists()

import torch

from tiny_train import cli
from tiny_train.metrics import StepMetrics


def test_config_from_args_overrides_core_training_values():
    args = cli.parse_args(
        [
            "train",
            "--model-name",
            "example/model",
            "--steps",
            "3",
            "--sequence-length",
            "64",
            "--micro-batch-size",
            "2",
        ]
    )

    config = cli.config_from_args(args)

    assert config.model_name == "example/model"
    assert config.steps == 3
    assert config.sequence_length == 64
    assert config.micro_batch_size == 2


def test_config_from_args_accepts_local_text_path():
    args = cli.parse_args(
        [
            "train",
            "--local-text-path",
            "/tmp/smoke.txt",
            "--max-examples",
            "4",
            "--max-tokens",
            "1024",
        ]
    )

    config = cli.config_from_args(args)

    assert config.local_text_path == "/tmp/smoke.txt"
    assert config.max_examples == 4
    assert config.max_tokens == 1024


def test_config_from_args_accepts_profiler_options():
    args = cli.parse_args(
        [
            "train",
            "--profile",
            "--profile-dir",
            "/tmp/tiny-train-profile",
        ]
    )

    config = cli.config_from_args(args)

    assert config.profile is True
    assert config.profile_dir == "/tmp/tiny-train-profile"


def test_run_train_uses_cuda_and_full_training_path(monkeypatch):
    calls = []

    monkeypatch.setattr(cli, "require_cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(cli, "resolve_dtype", lambda dtype, device: torch.float32)
    monkeypatch.setattr(cli, "set_seed", lambda seed: calls.append(("seed", seed)))
    monkeypatch.setattr(cli, "load_tokenizer", lambda model_name: object())
    monkeypatch.setattr(cli, "load_texts", lambda config: ["1 2 3 4 5"])
    monkeypatch.setattr(cli, "CausalTokenDataset", lambda **kwargs: [kwargs])
    monkeypatch.setattr(
        cli,
        "build_dataloader",
        lambda dataset, config, shuffle=True, sampler=None: [dataset[0]],
    )

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    monkeypatch.setattr(cli, "load_model", lambda config, device, torch_dtype: DummyModel())
    monkeypatch.setattr(cli, "count_trainable_parameters", lambda model: 1)
    monkeypatch.setattr(
        cli,
        "fit",
        lambda model,
        dataloader,
        optimizer,
        device,
        config,
        log=True,
        tokens_per_step_multiplier=1,
        profile_rank=0: type(
            "Result",
            (),
                {
                    "losses": [1.0, 0.5],
                    "step_metrics": [
                        StepMetrics(
                            step=1,
                            loss=1.0,
                            tokens=4,
                            forward_seconds=0.01,
                            backward_seconds=0.02,
                            optimizer_seconds=0.03,
                            elapsed_seconds=0.06,
                            tokens_per_second=66.7,
                        ),
                        StepMetrics(
                            step=2,
                            loss=0.5,
                            tokens=4,
                            forward_seconds=0.01,
                            backward_seconds=0.02,
                            optimizer_seconds=0.03,
                            elapsed_seconds=0.06,
                            tokens_per_second=66.7,
                        ),
                    ],
                        "total_tokens": 8,
                        "elapsed_seconds": 0.1,
                        "peak_memory_mib": None,
                        "profile_trace_path": None,
                },
            )(),
        )

    cli.run_train(cli.TrainConfig(steps=2, sequence_length=4, max_tokens=32))

    assert calls == [("seed", 1337)]

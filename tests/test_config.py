import pytest

from tiny_train.config import TrainConfig


def test_train_config_defaults_target_qwen3_full_finetune():
    config = TrainConfig()

    assert config.model_name == "Qwen/Qwen3-4B"
    assert config.full_finetune is True
    assert config.dtype == "bf16"
    assert config.sequence_length == 512
    assert config.micro_batch_size == 1
    assert config.steps == 20
    assert config.learning_rate == 1e-5
    assert config.weight_decay == 0.1
    assert config.attn_implementation == "eager"
    assert config.profile is False
    assert config.profile_dir == "runs/profiler"


def test_train_config_rejects_invalid_positive_values():
    with pytest.raises(ValueError, match="sequence_length must be positive"):
        TrainConfig(sequence_length=0)

    with pytest.raises(ValueError, match="micro_batch_size must be positive"):
        TrainConfig(micro_batch_size=0)

    with pytest.raises(ValueError, match="steps must be positive"):
        TrainConfig(steps=0)

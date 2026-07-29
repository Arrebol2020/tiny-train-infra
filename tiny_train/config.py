from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    model_name: str = "Qwen/Qwen3-4B"
    dataset_name: str = "roneneldan/TinyStories"
    dataset_split: str = "train"
    text_field: str = "text"
    local_text_path: str | None = None
    max_examples: int = 128
    max_tokens: int = 200_000
    sequence_length: int = 512
    micro_batch_size: int = 1
    steps: int = 20
    learning_rate: float = 1e-5
    weight_decay: float = 0.1
    seed: int = 1337
    dtype: str = "bf16"
    attn_implementation: str = "eager"
    log_every: int = 1
    num_workers: int = 0
    full_finetune: bool = True
    profile: bool = False
    profile_dir: str = "runs/profiler"

    def __post_init__(self) -> None:
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")
        if self.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive.")
        if self.steps <= 0:
            raise ValueError("steps must be positive.")
        if self.max_examples <= 0:
            raise ValueError("max_examples must be positive.")
        if self.max_tokens <= self.sequence_length:
            raise ValueError("max_tokens must be greater than sequence_length.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if self.dtype not in {"bf16", "fp32"}:
            raise ValueError("dtype must be either 'bf16' or 'fp32'.")
        if self.attn_implementation not in {"eager", "sdpa", "flash_attention_2"}:
            raise ValueError(
                "attn_implementation must be 'eager', 'sdpa', or 'flash_attention_2'."
            )
        if not self.profile_dir:
            raise ValueError("profile_dir must be non-empty.")

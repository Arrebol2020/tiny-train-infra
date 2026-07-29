from __future__ import annotations

import platform
import random

import torch

from tiny_train.config import TrainConfig


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for training. Run this project on the A100 "
            "machine with a CUDA-enabled PyTorch build."
        )
    return torch.device("cuda")


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "fp32":
        return torch.float32
    if dtype_name == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "BF16 was requested but this CUDA device does not support BF16."
            )
        return torch.bfloat16
    raise ValueError("dtype_name must be either 'bf16' or 'fp32'.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment_lines(
    config: TrainConfig,
    device: torch.device | None = None,
) -> list[str]:
    lines = [
        f"Python: {platform.python_version()}",
        f"PyTorch: {torch.__version__}",
        f"CUDA runtime reported by PyTorch: {torch.version.cuda}",
        f"Model: {config.model_name}",
        f"Default dtype: {config.dtype}",
    ]
    if device is not None and device.type == "cuda":
        lines.extend(
            [
                f"GPU: {torch.cuda.get_device_name(device)}",
                f"BF16 supported: {torch.cuda.is_bf16_supported()}",
            ]
        )
    else:
        lines.append(f"CUDA available: {torch.cuda.is_available()}")
    return lines

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StepMetrics:
    step: int
    loss: float
    tokens: int
    forward_seconds: float
    backward_seconds: float
    optimizer_seconds: float
    elapsed_seconds: float
    tokens_per_second: float


@dataclass(frozen=True)
class TrainStepResult:
    loss: float
    forward_seconds: float
    backward_seconds: float
    optimizer_seconds: float


@dataclass(frozen=True)
class TrainResult:
    losses: list[float]
    step_metrics: list[StepMetrics]
    total_tokens: int
    elapsed_seconds: float
    peak_memory_mib: float | None
    profile_trace_path: str | None = None


def cuda_memory_mib() -> tuple[float, float] | None:
    if not torch.cuda.is_available():
        return None
    allocated = torch.cuda.memory_allocated() / 1024**2
    peak = torch.cuda.max_memory_allocated() / 1024**2
    return allocated, peak

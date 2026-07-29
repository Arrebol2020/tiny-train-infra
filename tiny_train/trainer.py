from __future__ import annotations

import time
from itertools import cycle

import torch

from tiny_train.config import TrainConfig
from tiny_train.metrics import StepMetrics, TrainResult, TrainStepResult, cuda_memory_mib


def _synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {name: tensor.to(device) for name, tensor in batch.items()}


def train_step(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    return timed_train_step(model, batch, optimizer, device).loss


def timed_train_step(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> TrainStepResult:
    model.train()
    batch = move_batch_to_device(batch, device)
    optimizer.zero_grad(set_to_none=True)

    _synchronize_if_cuda(device)
    forward_start = time.perf_counter()
    outputs = model(input_ids=batch["input_ids"], labels=batch["labels"])
    loss = outputs.loss
    if loss is None:
        raise RuntimeError("Model did not return a loss.")
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Training loss is not finite: {loss.item()}")
    _synchronize_if_cuda(device)
    forward_seconds = time.perf_counter() - forward_start

    backward_start = time.perf_counter()
    loss.backward()
    _synchronize_if_cuda(device)
    backward_seconds = time.perf_counter() - backward_start

    optimizer_start = time.perf_counter()
    optimizer.step()
    _synchronize_if_cuda(device)
    optimizer_seconds = time.perf_counter() - optimizer_start

    return TrainStepResult(
        loss=float(loss.detach().cpu()),
        forward_seconds=forward_seconds,
        backward_seconds=backward_seconds,
        optimizer_seconds=optimizer_seconds,
    )


def fit(
    model: torch.nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: TrainConfig,
    log: bool = True,
    tokens_per_step_multiplier: int = 1,
) -> TrainResult:
    start_time = time.perf_counter()
    losses: list[float] = []
    step_metrics: list[StepMetrics] = []
    total_tokens = 0
    batches = cycle(dataloader)

    for step in range(1, config.steps + 1):
        batch = next(batches)
        local_tokens = int(batch["input_ids"].numel())
        global_tokens = local_tokens * tokens_per_step_multiplier
        step_start = time.perf_counter()
        step_result = timed_train_step(model, batch, optimizer, device)
        step_elapsed = time.perf_counter() - step_start
        losses.append(step_result.loss)
        total_tokens += global_tokens
        metrics = StepMetrics(
            step=step,
            loss=step_result.loss,
            tokens=global_tokens,
            forward_seconds=step_result.forward_seconds,
            backward_seconds=step_result.backward_seconds,
            optimizer_seconds=step_result.optimizer_seconds,
            elapsed_seconds=step_elapsed,
            tokens_per_second=global_tokens / max(step_elapsed, 1e-12),
        )
        step_metrics.append(metrics)
        if log and config.log_every > 0 and step % config.log_every == 0:
            print(
                f"step={step:04d} loss={metrics.loss:.4f} "
                f"tokens/s={metrics.tokens_per_second:.1f} "
                f"fwd={metrics.forward_seconds:.3f}s "
                f"bwd={metrics.backward_seconds:.3f}s "
                f"opt={metrics.optimizer_seconds:.3f}s"
            )

    elapsed = time.perf_counter() - start_time
    memory = cuda_memory_mib()
    peak_memory_mib = None if memory is None else memory[1]
    return TrainResult(
        losses=losses,
        step_metrics=step_metrics,
        total_tokens=total_tokens,
        elapsed_seconds=elapsed,
        peak_memory_mib=peak_memory_mib,
    )

from __future__ import annotations

import time
from itertools import cycle

import torch

from tiny_train.config import TrainConfig
from tiny_train.metrics import TrainResult, cuda_memory_mib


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
    model.train()
    batch = move_batch_to_device(batch, device)
    optimizer.zero_grad(set_to_none=True)
    outputs = model(input_ids=batch["input_ids"], labels=batch["labels"])
    loss = outputs.loss
    if loss is None:
        raise RuntimeError("Model did not return a loss.")
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Training loss is not finite: {loss.item()}")
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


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
    total_tokens = 0
    batches = cycle(dataloader)

    for step in range(1, config.steps + 1):
        batch = next(batches)
        tokens = int(batch["input_ids"].numel())
        step_start = time.perf_counter()
        loss = train_step(model, batch, optimizer, device)
        step_elapsed = time.perf_counter() - step_start
        losses.append(loss)
        total_tokens += tokens * tokens_per_step_multiplier
        if log and config.log_every > 0 and step % config.log_every == 0:
            tokens_per_second = (
                tokens * tokens_per_step_multiplier / max(step_elapsed, 1e-12)
            )
            print(f"step={step:04d} loss={loss:.4f} tokens/s={tokens_per_second:.1f}")

    elapsed = time.perf_counter() - start_time
    memory = cuda_memory_mib()
    peak_memory_mib = None if memory is None else memory[1]
    return TrainResult(
        losses=losses,
        total_tokens=total_tokens,
        elapsed_seconds=elapsed,
        peak_memory_mib=peak_memory_mib,
    )

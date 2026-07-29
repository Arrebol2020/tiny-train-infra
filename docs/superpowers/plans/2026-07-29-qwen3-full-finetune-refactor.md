# Qwen3 Full-Finetune Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor the repository into a lightweight `tiny_train` package that can run a single-GPU full finetune smoke run for `Qwen/Qwen3-4B`.

**Architecture:** Keep `train.py` as a thin entrypoint and move runtime logic into focused modules under `tiny_train/`. Unit tests avoid downloading Qwen by using fake tokenizers and tiny local PyTorch modules. The real Qwen path is validated manually through CLI stages using the `twinkle` Python environment.

**Tech Stack:** Python, PyTorch, Hugging Face `transformers`, Hugging Face `datasets`, pytest.

## Global Constraints

- The main training model is `Qwen/Qwen3-4B`.
- Full finetuning is the default; all model parameters remain trainable.
- Default dtype is BF16 on CUDA.
- Default sequence length is 512.
- Default micro batch size is 1.
- Default train steps is 20.
- Default learning rate is `1e-5`.
- Default weight decay is `0.1`.
- The `data` stage must not require CUDA.
- The `train` stage must require CUDA.
- Do not add AMP/GradScaler abstractions in this refactor.
- Do not add DDP, profiler integration, activation checkpointing, checkpoint save/resume, tensor parallelism, pipeline parallelism, ZeRO, FSDP, MoE, or expert parallelism in this refactor.

---

## File Structure

- Modify `train.py`: thin wrapper around `tiny_train.cli.main`.
- Create `tiny_train/__init__.py`: package marker and version string.
- Create `tiny_train/config.py`: `TrainConfig` dataclass and validation.
- Create `tiny_train/utils.py`: CUDA checks, seed setup, dtype resolution, environment info.
- Create `tiny_train/data.py`: text loading, tokenization, fixed-window causal dataset, DataLoader helper.
- Create `tiny_train/model.py`: tokenizer/model loading for Hugging Face causal LMs.
- Create `tiny_train/metrics.py`: step metrics and CUDA memory formatting.
- Create `tiny_train/trainer.py`: single-GPU full-finetune train step and loop.
- Create `tiny_train/cli.py`: `env`, `data`, and `train` commands.
- Modify `requirements.txt`: keep direct dependencies needed by runtime and tests.
- Modify `README.md`: document the new Qwen3 full-finetune baseline commands.
- Create `tests/test_config.py`: config defaults and validation tests.
- Create `tests/test_data.py`: fake-tokenizer data tests.
- Create `tests/test_trainer.py`: tiny model trainer tests.
- Modify `tests/test_environment.py`: point old environment tests at `tiny_train.utils`.

---

### Task 1: Package Skeleton, Config, and Utilities

**Files:**
- Modify: `train.py`
- Create: `tiny_train/__init__.py`
- Create: `tiny_train/config.py`
- Create: `tiny_train/utils.py`
- Create: `tiny_train/cli.py`
- Create: `tests/test_config.py`
- Modify: `tests/test_environment.py`

**Interfaces:**
- Produces: `tiny_train.config.TrainConfig`
- Produces: `tiny_train.utils.require_cuda() -> torch.device`
- Produces: `tiny_train.utils.resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype`
- Produces: `tiny_train.utils.set_seed(seed: int) -> None`
- Produces: `tiny_train.utils.environment_lines(config: TrainConfig, device: torch.device | None = None) -> list[str]`
- Produces: `tiny_train.cli.main(argv: list[str] | None = None) -> None`
- Produces: `python train.py env`

- [ ] **Step 1: Write failing config tests**

Create `tests/test_config.py`:

```python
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


def test_train_config_rejects_invalid_positive_values():
    with pytest.raises(ValueError, match="sequence_length must be positive"):
        TrainConfig(sequence_length=0)

    with pytest.raises(ValueError, match="micro_batch_size must be positive"):
        TrainConfig(micro_batch_size=0)

    with pytest.raises(ValueError, match="steps must be positive"):
        TrainConfig(steps=0)
```

- [ ] **Step 2: Update environment tests to target utilities**

Replace `tests/test_environment.py` with:

```python
import pytest
import torch

from tiny_train import utils


def test_require_cuda_raises_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is required"):
        utils.require_cuda()


def test_require_cuda_returns_cuda_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    device = utils.require_cuda()

    assert device == torch.device("cuda")


def test_resolve_dtype_maps_bf16_to_torch_dtype():
    assert utils.resolve_dtype("bf16", torch.device("cuda")) == torch.bfloat16
```

- [ ] **Step 3: Run tests and verify they fail**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest tests/test_config.py tests/test_environment.py -v
```

Expected: import failure because `tiny_train` does not exist.

- [ ] **Step 4: Implement package skeleton and config**

Create `tiny_train/__init__.py`:

```python
__version__ = "0.1.0"
```

Create `tiny_train/config.py`:

```python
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
    log_every: int = 1
    num_workers: int = 0
    full_finetune: bool = True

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
```

- [ ] **Step 5: Implement utilities**

Create `tiny_train/utils.py`:

```python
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
            raise RuntimeError("BF16 was requested but this CUDA device does not support BF16.")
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
```

- [ ] **Step 6: Add CLI shell and thin train.py entrypoint**

Replace `train.py` with:

```python
from __future__ import annotations

from tiny_train.cli import main


if __name__ == "__main__":
    main()
```

Create `tiny_train/cli.py`:

```python
from __future__ import annotations

import argparse

from tiny_train.config import TrainConfig
from tiny_train.utils import environment_lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["env", "data", "train"])
    parser.add_argument("--model-name", default=TrainConfig.model_name)
    parser.add_argument("--steps", type=int, default=TrainConfig.steps)
    parser.add_argument("--sequence-length", type=int, default=TrainConfig.sequence_length)
    parser.add_argument("--micro-batch-size", type=int, default=TrainConfig.micro_batch_size)
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        model_name=args.model_name,
        steps=args.steps,
        sequence_length=args.sequence_length,
        micro_batch_size=args.micro_batch_size,
    )


def run_env(config: TrainConfig) -> None:
    for line in environment_lines(config):
        print(line)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = config_from_args(args)
    if args.stage == "env":
        run_env(config)
        return
    raise NotImplementedError(f"Stage {args.stage!r} is not implemented yet.")
```

- [ ] **Step 7: Run tests and env stage**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest tests/test_config.py tests/test_environment.py -v
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py env
```

Expected: tests pass; env stage prints Python, PyTorch, CUDA runtime, model, dtype, and CUDA availability.

- [ ] **Step 8: Commit**

```bash
git add train.py tiny_train tests/test_config.py tests/test_environment.py
git commit -m "refactor: add qwen training package skeleton"
```

---

### Task 2: Data Pipeline

**Files:**
- Create: `tiny_train/data.py`
- Create: `tests/test_data.py`

**Interfaces:**
- Consumes: `TrainConfig`
- Produces: `build_causal_example(token_ids: list[int], sequence_length: int) -> tuple[torch.Tensor, torch.Tensor]`
- Produces: `CausalTokenDataset(texts: list[str], tokenizer, sequence_length: int, max_tokens: int | None = None)`
- Produces: `load_texts(config: TrainConfig) -> list[str]`
- Produces: `build_dataloader(dataset: torch.utils.data.Dataset, config: TrainConfig, shuffle: bool = True) -> torch.utils.data.DataLoader`

- [ ] **Step 1: Write failing data tests**

Create `tests/test_data.py`:

```python
import torch

from tiny_train.config import TrainConfig
from tiny_train.data import CausalTokenDataset, build_causal_example, build_dataloader


class FakeTokenizer:
    eos_token_id = 99

    def encode(self, text, add_special_tokens=False):
        return [int(piece) for piece in text.split()]


def test_build_causal_example_shifts_labels_by_one_token():
    input_ids, labels = build_causal_example([12, 35, 81, 46], sequence_length=3)

    assert torch.equal(input_ids, torch.tensor([12, 35, 81]))
    assert torch.equal(labels, torch.tensor([35, 81, 46]))


def test_causal_token_dataset_builds_fixed_windows():
    dataset = CausalTokenDataset(
        texts=["1 2 3 4", "5 6 7 8"],
        tokenizer=FakeTokenizer(),
        sequence_length=3,
    )

    assert len(dataset) == 3
    first = dataset[0]
    assert torch.equal(first["input_ids"], torch.tensor([1, 2, 3]))
    assert torch.equal(first["labels"], torch.tensor([2, 3, 4]))


def test_build_dataloader_returns_batch_dict():
    config = TrainConfig(sequence_length=3, micro_batch_size=2, max_tokens=32)
    dataset = CausalTokenDataset(["1 2 3 4 5 6 7 8"], FakeTokenizer(), sequence_length=3)
    dataloader = build_dataloader(dataset, config, shuffle=False)

    batch = next(iter(dataloader))

    assert set(batch) == {"input_ids", "labels"}
    assert batch["input_ids"].shape == (2, 3)
    assert batch["labels"].shape == (2, 3)
```

- [ ] **Step 2: Run data tests and verify failure**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest tests/test_data.py -v
```

Expected: import failure because `tiny_train.data` does not exist.

- [ ] **Step 3: Implement data module**

Create `tiny_train/data.py`:

```python
from __future__ import annotations

from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from tiny_train.config import TrainConfig


def build_causal_example(
    token_ids: list[int],
    sequence_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    required = sequence_length + 1
    if len(token_ids) < required:
        raise ValueError(
            f"Need at least {required} tokens to build a sequence of length "
            f"{sequence_length}, but received {len(token_ids)}."
        )
    window = torch.tensor(token_ids[:required], dtype=torch.long)
    return window[:-1], window[1:]


class CausalTokenDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        tokenizer,
        sequence_length: int,
        max_tokens: int | None = None,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive.")
        token_ids: list[int] = []
        for text in texts:
            token_ids.extend(tokenizer.encode(text, add_special_tokens=False))
            if tokenizer.eos_token_id is not None:
                token_ids.append(tokenizer.eos_token_id)
            if max_tokens is not None and len(token_ids) >= max_tokens:
                token_ids = token_ids[:max_tokens]
                break
        self.sequence_length = sequence_length
        self.window_size = sequence_length + 1
        usable = len(token_ids) - (len(token_ids) % self.window_size)
        if usable < self.window_size:
            raise ValueError(f"Not enough tokens to build one sequence of length {sequence_length}.")
        self.tokens = torch.tensor(token_ids[:usable], dtype=torch.long)

    def __len__(self) -> int:
        return self.tokens.numel() // self.window_size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = index * self.window_size
        window = self.tokens[start : start + self.window_size]
        return {"input_ids": window[:-1], "labels": window[1:]}


def load_texts(config: TrainConfig) -> list[str]:
    if config.local_text_path is not None:
        path = Path(config.local_text_path)
        if not path.exists():
            raise FileNotFoundError(f"Local text file does not exist: {path}")
        text = path.read_text(encoding="utf-8")
        return [block.strip() for block in text.split("\n\n") if block.strip()][: config.max_examples]

    try:
        dataset = load_dataset(config.dataset_name, split=config.dataset_split)
    except Exception as exc:
        raise RuntimeError(f"Failed to load dataset {config.dataset_name!r}.") from exc
    count = min(config.max_examples, len(dataset))
    return [str(dataset[index][config.text_field]) for index in range(count)]


def build_dataloader(
    dataset: Dataset,
    config: TrainConfig,
    shuffle: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.micro_batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
    )
```

- [ ] **Step 4: Inspect dataset item interface**
Inspect `tiny_train/data.py` and verify `CausalTokenDataset.__getitem__` returns a dictionary with exactly `input_ids` and `labels`, because the trainer and default PyTorch collate path consume batch dictionaries.

- [ ] **Step 5: Run data tests**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest tests/test_data.py -v
```

Expected: all data tests pass.

- [ ] **Step 6: Commit**

```bash
git add tiny_train/data.py tests/test_data.py
git commit -m "feat: add causal data pipeline"
```

---

### Task 3: Hugging Face Model and Tokenizer Loading

**Files:**
- Create: `tiny_train/model.py`
- Modify: `requirements.txt`
- Modify: `tiny_train/cli.py`

**Interfaces:**
- Consumes: `TrainConfig`
- Produces: `load_tokenizer(model_name: str) -> transformers.PreTrainedTokenizerBase`
- Produces: `load_model(config: TrainConfig, device: torch.device) -> torch.nn.Module`
- Produces: `count_trainable_parameters(model: torch.nn.Module) -> int`

- [ ] **Step 1: Write model-loading tests with monkeypatches**

Create `tests/test_model_loading.py`:

```python
import torch

from tiny_train.config import TrainConfig
from tiny_train import model as model_lib


class DummyTokenizer:
    pad_token = None
    eos_token = "<eos>"
    eos_token_id = 0


class DummyCausalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = type("Config", (), {"use_cache": True})()
        self.linear = torch.nn.Linear(2, 2)

    def to(self, device):
        super().to(device)
        return self


def test_load_tokenizer_sets_pad_token(monkeypatch):
    tokenizer = DummyTokenizer()
    monkeypatch.setattr(model_lib.AutoTokenizer, "from_pretrained", lambda name, use_fast=True: tokenizer)

    loaded = model_lib.load_tokenizer("Qwen/Qwen3-4B")

    assert loaded.pad_token == "<eos>"


def test_load_model_keeps_all_parameters_trainable(monkeypatch):
    dummy = DummyCausalLM()

    def fake_from_pretrained(model_name, torch_dtype):
        assert model_name == "Qwen/Qwen3-4B"
        assert torch_dtype == torch.bfloat16
        return dummy

    monkeypatch.setattr(model_lib.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    config = TrainConfig()

    loaded = model_lib.load_model(config, torch.device("cpu"), torch_dtype=torch.bfloat16)

    assert loaded.config.use_cache is False
    assert all(parameter.requires_grad for parameter in loaded.parameters())
```

- [ ] **Step 2: Run model-loading tests and verify failure**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest tests/test_model_loading.py -v
```

Expected: import failure because `tiny_train.model` does not exist.

- [ ] **Step 3: Implement model module**

Create `tiny_train/model.py`:

```python
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from tiny_train.config import TrainConfig


def load_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load tokenizer for {model_name!r}.") from exc
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(
    config: TrainConfig,
    device: torch.device,
    torch_dtype: torch.dtype,
) -> torch.nn.Module:
    try:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=torch_dtype,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load model {config.model_name!r}.") from exc
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad = config.full_finetune
    return model.to(device)


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
```

- [ ] **Step 4: Ensure requirements include runtime dependencies**

Set `requirements.txt` to:

```text
torch
datasets
transformers
pytest
```

- [ ] **Step 5: Run model-loading tests**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest tests/test_model_loading.py -v
```

Expected: all model-loading tests pass.

- [ ] **Step 6: Commit**

```bash
git add tiny_train/model.py requirements.txt tests/test_model_loading.py
git commit -m "feat: add qwen model loading"
```

---

### Task 4: Single-GPU Trainer and Metrics

**Files:**
- Create: `tiny_train/metrics.py`
- Create: `tiny_train/trainer.py`
- Create: `tests/test_trainer.py`

**Interfaces:**
- Consumes: batch dictionaries with `input_ids` and `labels`
- Produces: `StepMetrics`
- Produces: `TrainResult`
- Produces: `move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]`
- Produces: `train_step(model: torch.nn.Module, batch: dict[str, torch.Tensor], optimizer: torch.optim.Optimizer, device: torch.device) -> float`
- Produces: `fit(model: torch.nn.Module, dataloader, optimizer: torch.optim.Optimizer, device: torch.device, config: TrainConfig) -> TrainResult`

- [ ] **Step 1: Write trainer tests**

Create `tests/test_trainer.py`:

```python
import torch

from tiny_train.config import TrainConfig
from tiny_train.trainer import fit, train_step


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
    assert any(not torch.equal(old, new) for old, new in zip(before, model.parameters()))


def test_fit_collects_loss_and_token_metrics():
    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    config = TrainConfig(sequence_length=4, steps=3, micro_batch_size=2, max_tokens=32, log_every=0)
    result = fit(model, [repeated_batch()], optimizer, torch.device("cpu"), config)

    assert len(result.losses) == 3
    assert result.total_tokens == 24
    assert result.elapsed_seconds >= 0
```

- [ ] **Step 2: Run trainer tests and verify failure**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest tests/test_trainer.py -v
```

Expected: import failure because `tiny_train.trainer` does not exist.

- [ ] **Step 3: Implement metrics module**

Create `tiny_train/metrics.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StepMetrics:
    step: int
    loss: float
    tokens: int
    elapsed_seconds: float
    tokens_per_second: float


@dataclass(frozen=True)
class TrainResult:
    losses: list[float]
    total_tokens: int
    elapsed_seconds: float
    peak_memory_mib: float | None


def cuda_memory_mib() -> tuple[float, float] | None:
    if not torch.cuda.is_available():
        return None
    allocated = torch.cuda.memory_allocated() / 1024**2
    peak = torch.cuda.max_memory_allocated() / 1024**2
    return allocated, peak
```

- [ ] **Step 4: Implement trainer module**

Create `tiny_train/trainer.py`:

```python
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
        total_tokens += tokens
        if config.log_every > 0 and step % config.log_every == 0:
            tokens_per_second = tokens / max(step_elapsed, 1e-12)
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
```

- [ ] **Step 5: Run trainer tests**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest tests/test_trainer.py -v
```

Expected: all trainer tests pass.

- [ ] **Step 6: Commit**

```bash
git add tiny_train/metrics.py tiny_train/trainer.py tests/test_trainer.py
git commit -m "feat: add single gpu trainer loop"
```

---

### Task 5: Wire Real Train CLI and Documentation

**Files:**
- Modify: `tiny_train/cli.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `load_tokenizer`, `load_model`, `CausalTokenDataset`, `build_dataloader`, `fit`
- Produces: `python train.py data`
- Produces: `python train.py train`

- [ ] **Step 1: Add CLI integration test with monkeypatches**

Create `tests/test_cli.py`:

```python
import torch

from tiny_train import cli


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


def test_run_train_uses_cuda_and_full_training_path(monkeypatch):
    calls = []

    monkeypatch.setattr(cli, "require_cuda", lambda: torch.device("cpu"))
    monkeypatch.setattr(cli, "resolve_dtype", lambda dtype, device: torch.float32)
    monkeypatch.setattr(cli, "set_seed", lambda seed: calls.append(("seed", seed)))
    monkeypatch.setattr(cli, "load_tokenizer", lambda model_name: object())
    monkeypatch.setattr(cli, "load_texts", lambda config: ["1 2 3 4 5"])
    monkeypatch.setattr(cli, "CausalTokenDataset", lambda **kwargs: [kwargs])
    monkeypatch.setattr(cli, "build_dataloader", lambda dataset, config: [dataset[0]])

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    monkeypatch.setattr(cli, "load_model", lambda config, device, torch_dtype: DummyModel())
    monkeypatch.setattr(cli, "count_trainable_parameters", lambda model: 1)
    monkeypatch.setattr(
        cli,
        "fit",
        lambda model, dataloader, optimizer, device, config: type(
            "Result",
            (),
            {"losses": [1.0, 0.5], "total_tokens": 8, "elapsed_seconds": 0.1, "peak_memory_mib": None},
        )(),
    )

    cli.run_train(cli.TrainConfig(steps=2, sequence_length=4, max_tokens=32))

    assert calls == [("seed", 1337)]
```

- [ ] **Step 2: Run CLI tests and verify failure**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest tests/test_cli.py -v
```

Expected: failure because `run_train` is not wired yet.

- [ ] **Step 3: Wire data and train CLI**

Update `tiny_train/cli.py` to import:

```python
import torch

from tiny_train.data import CausalTokenDataset, build_dataloader, load_texts
from tiny_train.model import count_trainable_parameters, load_model, load_tokenizer
from tiny_train.trainer import fit
from tiny_train.utils import environment_lines, require_cuda, resolve_dtype, set_seed
```

Add:

```python
def run_data(config: TrainConfig) -> None:
    tokenizer = load_tokenizer(config.model_name)
    texts = load_texts(config)
    dataset = CausalTokenDataset(
        texts=texts,
        tokenizer=tokenizer,
        sequence_length=config.sequence_length,
        max_tokens=config.max_tokens,
    )
    first = dataset[0]
    print(f"text examples: {len(texts)}")
    print(f"dataset windows: {len(dataset)}")
    print(f"input_ids shape: {tuple(first['input_ids'].shape)}")
    print(f"labels shape: {tuple(first['labels'].shape)}")
    print(f"first input ids: {first['input_ids'][:16].tolist()}")
    print(f"first label ids: {first['labels'][:16].tolist()}")
```

Add:

```python
def run_train(config: TrainConfig) -> None:
    device = require_cuda()
    torch_dtype = resolve_dtype(config.dtype, device)
    set_seed(config.seed)
    tokenizer = load_tokenizer(config.model_name)
    texts = load_texts(config)
    dataset = CausalTokenDataset(
        texts=texts,
        tokenizer=tokenizer,
        sequence_length=config.sequence_length,
        max_tokens=config.max_tokens,
    )
    dataloader = build_dataloader(dataset, config)
    model = load_model(config, device=device, torch_dtype=torch_dtype)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    print(f"trainable parameters: {count_trainable_parameters(model):,}")
    print(f"dataset windows: {len(dataset)}")
    result = fit(model, dataloader, optimizer, device, config)
    first_loss = result.losses[0]
    final_loss = result.losses[-1]
    tokens_per_second = result.total_tokens / max(result.elapsed_seconds, 1e-12)
    print(f"first loss: {first_loss:.4f}")
    print(f"final loss: {final_loss:.4f}")
    print(f"elapsed seconds: {result.elapsed_seconds:.2f}")
    print(f"tokens/s: {tokens_per_second:.1f}")
    if result.peak_memory_mib is not None:
        print(f"peak CUDA memory MiB: {result.peak_memory_mib:.1f}")
```

Update `main`:

```python
    if args.stage == "data":
        run_data(config)
        return
    if args.stage == "train":
        run_train(config)
        return
```

- [ ] **Step 4: Run CLI tests**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest tests/test_cli.py -v
```

Expected: all CLI tests pass.

- [ ] **Step 5: Update README**

Replace `README.md` with:

```markdown
# Tiny Train Infra

A step-by-step project for learning large-model training infrastructure with a real full-finetune baseline.

The current mainline target is `Qwen/Qwen3-4B` full finetuning on one A100. Tiny local models are used only for unit tests and sanity checks.

## Environment

Use the local `twinkle` environment:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pip install -r requirements.txt
```

## Stages

Inspect the local environment:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py env
```

Inspect tokenization and causal windows:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py data
```

Run a short single-GPU Qwen3 full-finetune smoke run:

```bash
CUDA_VISIBLE_DEVICES=0 /opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py train
```

Default training settings:

```text
model_name = Qwen/Qwen3-4B
dtype = bf16
sequence_length = 512
micro_batch_size = 1
steps = 20
learning_rate = 1e-5
weight_decay = 0.1
```

## Roadmap

```text
single-GPU Qwen3 full finetune
-> AMP / GradScaler
-> hand-written DDP
-> profiler and GPU utilization analysis
-> activation checkpointing
-> tensor parallelism
-> pipeline parallelism
-> ZeRO-1 / ZeRO-2 / ZeRO-3(FSDP)
-> MoE and expert parallelism
```
```

- [ ] **Step 6: Run full local test suite**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest -v
```

Expected: all tests pass.

- [ ] **Step 7: Run non-training CLI smoke checks**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py env
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py data --sequence-length 32
```

Expected: env prints local runtime info; data prints one tokenized causal example. If tokenizer or dataset downloads fail due to network restrictions, rerun only the failing command with network approval.

- [ ] **Step 8: Commit**

```bash
git add tiny_train/cli.py README.md tests/test_cli.py
git commit -m "feat: wire qwen full finetune cli"
```

---

### Task 6: First Real Qwen3 Full-Finetune Smoke Run

**Files:**
- Modify: `README.md`
- Modify: runtime code only if the smoke run reveals a concrete bug.

**Interfaces:**
- Consumes: `python train.py train`
- Produces: documented first-run metrics.

- [ ] **Step 1: Run real training smoke**

Run:

```bash
CUDA_VISIBLE_DEVICES=0 /opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py train
```

Expected: the run downloads or loads `Qwen/Qwen3-4B`, performs 20 optimizer steps, prints finite loss values, tokens per second, elapsed seconds, and peak CUDA memory.

- [ ] **Step 2: If the run fails for missing dependencies, install direct dependencies**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pip install -r requirements.txt
```

Expected: direct runtime dependencies are installed in the `twinkle` environment.

- [ ] **Step 3: If the run fails for CUDA memory, lower sequence length**

Run:

```bash
CUDA_VISIBLE_DEVICES=0 /opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py train --sequence-length 256 --steps 5
```

Expected: the lower-memory smoke run completes. Keep the default at 512 unless 512 consistently fails on the target A100.

- [ ] **Step 4: Record observed metrics**

Append this section to `README.md` with the observed values:

```markdown
## First Qwen3 Full-Finetune Smoke Result

```text
Python:
PyTorch:
CUDA:
GPU:
model:
sequence_length:
micro_batch_size:
steps:
first loss:
final loss:
elapsed seconds:
tokens/s:
peak CUDA memory MiB:
```
```

- [ ] **Step 5: Run final verification**

Run:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python -m pytest -v
CUDA_VISIBLE_DEVICES=0 /opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py train --steps 2 --sequence-length 256
```

Expected: tests pass and short Qwen training verification completes with finite loss.

- [ ] **Step 6: Commit**

```bash
git add README.md tiny_train train.py tests
git commit -m "docs: record qwen full finetune smoke run"
```

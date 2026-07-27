# Tiny Transformer First Milestone Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a single-file, single-A100 Tiny Transformer training program that loads TinyStories with the GPT-2 tokenizer, learns next-token prediction, and generates a short continuation from `Once upon a time`.

**Architecture:** Keep all runtime code in `train.py` for the first milestone, but organise it into small functions and classes that can be imported by tests. Add command-line stages (`env`, `data`, `step`, `train`, `generate`) so each learning step can be run and verified independently before moving on. Use pure unit tests for tensor/data logic and short CPU tests for model correctness; use one A100 for manual integration runs.

**Tech Stack:** Python, PyTorch, Hugging Face `datasets`, Hugging Face `transformers`, pytest, NVIDIA CUDA/A100.

## Global Constraints

- Initial execution uses one NVIDIA A100 80 GB only.
- Dataset is TinyStories and tokenizer is GPT-2.
- Model is a self-written decoder-only causal Transformer.
- First runnable implementation remains in one `train.py` file.
- Prioritise clarity and correctness over peak throughput.
- Do not add DDP, FSDP/ZeRO, tensor/pipeline parallelism, gradient accumulation, production logging, or custom CUDA/Triton in this milestone.
- Fail clearly when CUDA is unavailable, downloads fail, context length is exceeded, shapes disagree, or loss is non-finite.

---

## File Structure

- Create `train.py`: environment checks, data preparation, model, training loop, generation, and CLI stages.
- Create `requirements.txt`: direct Python dependencies for this milestone.
- Create `README.md`: exact setup and stage-by-stage commands.
- Create `tests/test_data.py`: causal-shift and fixed-window dataset tests.
- Create `tests/test_model.py`: shape and causal-mask tests.
- Create `tests/test_training.py`: backward, parameter-update, and tiny-overfit tests.
- Create `tests/test_generation.py`: generation length and context-limit tests.

---

### Task 1: Project Scaffold and CUDA Environment Check

**Files:**
- Create: `train.py`
- Create: `requirements.txt`
- Create: `README.md`
- Create: `tests/test_environment.py`

**Interfaces:**
- Produces: `require_cuda() -> torch.device`
- Produces: `print_environment(device: torch.device) -> None`
- Produces: CLI command `python train.py env`

- [ ] **Step 1: Write the failing environment tests**

```python
# tests/test_environment.py
import pytest
import torch

import train


def test_require_cuda_raises_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is required"):
        train.require_cuda()


def test_require_cuda_returns_cuda_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    device = train.require_cuda()

    assert device == torch.device("cuda")
```

- [ ] **Step 2: Run the test and verify it fails**

Run:

```bash
pytest tests/test_environment.py -v
```

Expected: collection fails because `train.py` or `require_cuda` does not exist.

- [ ] **Step 3: Add the minimal environment implementation and CLI**

```python
# train.py
from __future__ import annotations

import argparse

import torch


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this project. Run it on the A100 machine "
            "and verify that the CUDA-enabled PyTorch build is installed."
        )
    return torch.device("cuda")


def print_environment(device: torch.device) -> None:
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA runtime reported by PyTorch: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=["env", "data", "step", "train", "generate"],
        help="Run one independently verifiable project stage.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "env":
        device = require_cuda()
        print_environment(device)
        return
    raise NotImplementedError(f"Stage {args.stage!r} is not implemented yet.")


if __name__ == "__main__":
    main()
```

```text
# requirements.txt
torch
datasets
transformers
pytest
```

- [ ] **Step 4: Add exact setup instructions**

```markdown
# Tiny Train Infra

## Setup

Create and activate a Python environment, install a CUDA-enabled PyTorch build
appropriate for the A100 machine, then install the remaining dependencies:

```bash
pip install datasets transformers pytest
```

Verify the environment:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py env
```
```

- [ ] **Step 5: Run tests and the A100 smoke check**

Run locally:

```bash
pytest tests/test_environment.py -v
```

Expected: 2 passed.

Run on the A100 machine:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py env
```

Expected: prints PyTorch version, CUDA version, A100 device name, and BF16 support.

- [ ] **Step 6: Commit**

```bash
git add train.py requirements.txt README.md tests/test_environment.py
git commit -m "feat: add project scaffold and CUDA check"
```

---

### Task 2: TinyStories Loading and Causal Example Construction

**Files:**
- Modify: `train.py`
- Create: `tests/test_data.py`
- Modify: `README.md`

**Interfaces:**
- Produces: `build_causal_example(token_ids: list[int], sequence_length: int) -> tuple[torch.Tensor, torch.Tensor]`
- Produces: `load_tokenizer()` returning a GPT-2 tokenizer with `pad_token` set to `eos_token`
- Produces: `load_story_texts(split: str, max_examples: int) -> list[str]`
- Produces: CLI command `python train.py data`

- [ ] **Step 1: Write failing tests for shifted labels and input validation**

```python
# tests/test_data.py
import pytest
import torch

import train


def test_build_causal_example_shifts_labels_by_one_token():
    input_ids, labels = train.build_causal_example(
        token_ids=[12, 35, 81, 46, 93, 20],
        sequence_length=5,
    )

    assert torch.equal(input_ids, torch.tensor([12, 35, 81, 46, 93]))
    assert torch.equal(labels, torch.tensor([35, 81, 46, 93, 20]))


def test_build_causal_example_rejects_too_few_tokens():
    with pytest.raises(ValueError, match="at least 6 tokens"):
        train.build_causal_example([1, 2, 3], sequence_length=5)
```

- [ ] **Step 2: Run the tests and verify they fail**

```bash
pytest tests/test_data.py -v
```

Expected: fails because `build_causal_example` does not exist.

- [ ] **Step 3: Implement the pure causal-shift function**

```python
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
```

- [ ] **Step 4: Run the pure data tests**

```bash
pytest tests/test_data.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Add tokenizer and TinyStories loading with clear download errors**

```python
from datasets import load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase


def load_tokenizer() -> PreTrainedTokenizerBase:
    try:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
    except Exception as exc:
        raise RuntimeError("Failed to download or load the GPT-2 tokenizer.") from exc

    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_story_texts(split: str, max_examples: int) -> list[str]:
    try:
        dataset = load_dataset("roneneldan/TinyStories", split=split)
    except Exception as exc:
        raise RuntimeError("Failed to download or load TinyStories.") from exc

    count = min(max_examples, len(dataset))
    return [dataset[index]["text"] for index in range(count)]
```

- [ ] **Step 6: Implement the `data` CLI stage**

The stage must:

```python
def run_data_stage() -> None:
    tokenizer = load_tokenizer()
    story = load_story_texts(split="train", max_examples=1)[0]
    token_ids = tokenizer.encode(story, add_special_tokens=False)
    input_ids, labels = build_causal_example(token_ids, sequence_length=32)

    print("Raw story:\n", story[:500])
    print("\nFirst token IDs:\n", token_ids[:33])
    print("\ninput_ids:\n", input_ids.tolist())
    print("\nlabels:\n", labels.tolist())
```

Update `main()` so `stage == "data"` calls `run_data_stage()` without requiring CUDA.

- [ ] **Step 7: Run the data stage**

```bash
python train.py data
```

Expected: one TinyStories example, 33 token IDs, and labels shifted exactly one position from inputs.

- [ ] **Step 8: Document and commit**

Add the `python train.py data` command and expected output description to `README.md`.

```bash
git add train.py tests/test_data.py README.md
git commit -m "feat: load TinyStories and build causal examples"
```

---

### Task 3: Fixed-Window TinyStories Dataset

**Files:**
- Modify: `train.py`
- Modify: `tests/test_data.py`

**Interfaces:**
- Produces: `CausalTokenDataset(torch.utils.data.Dataset)`
- Constructor: `CausalTokenDataset(texts: list[str], tokenizer, sequence_length: int, max_tokens: int | None = None)`
- `__getitem__(index) -> tuple[input_ids, labels]`, each tensor shaped `[sequence_length]`

- [ ] **Step 1: Add failing dataset tests using a deterministic fake tokenizer**

```python
class FakeTokenizer:
    eos_token_id = 99

    def encode(self, text, add_special_tokens=False):
        return [int(piece) for piece in text.split()]


def test_causal_token_dataset_builds_non_overlapping_windows():
    dataset = train.CausalTokenDataset(
        texts=["1 2 3 4", "5 6 7 8"],
        tokenizer=FakeTokenizer(),
        sequence_length=3,
    )

    assert len(dataset) == 2
    first_inputs, first_labels = dataset[0]
    assert torch.equal(first_inputs, torch.tensor([1, 2, 3]))
    assert torch.equal(first_labels, torch.tensor([2, 3, 4]))


def test_causal_token_dataset_returns_fixed_shapes():
    dataset = train.CausalTokenDataset(
        texts=["1 2 3 4 5 6 7 8"],
        tokenizer=FakeTokenizer(),
        sequence_length=3,
    )

    for input_ids, labels in dataset:
        assert input_ids.shape == (3,)
        assert labels.shape == (3,)
        assert input_ids.dtype == torch.long
        assert labels.dtype == torch.long
```

- [ ] **Step 2: Run tests and verify failure**

```bash
pytest tests/test_data.py -v
```

Expected: fails because `CausalTokenDataset` does not exist.

- [ ] **Step 3: Implement token concatenation and windows**

```python
from torch.utils.data import Dataset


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
            token_ids.append(tokenizer.eos_token_id)
            if max_tokens is not None and len(token_ids) >= max_tokens:
                token_ids = token_ids[:max_tokens]
                break

        window_size = sequence_length + 1
        usable = (len(token_ids) // window_size) * window_size
        self.tokens = torch.tensor(token_ids[:usable], dtype=torch.long)
        self.sequence_length = sequence_length
        self.window_size = window_size

        if usable < window_size:
            raise ValueError(
                f"Not enough tokens to build one training example of length "
                f"{sequence_length}."
            )

    def __len__(self) -> int:
        return self.tokens.numel() // self.window_size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = index * self.window_size
        window = self.tokens[start : start + self.window_size]
        return window[:-1], window[1:]
```

- [ ] **Step 4: Run all data tests**

```bash
pytest tests/test_data.py -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add train.py tests/test_data.py
git commit -m "feat: add fixed-window causal token dataset"
```

---

### Task 4: Decoder-Only Tiny Transformer

**Files:**
- Modify: `train.py`
- Create: `tests/test_model.py`

**Interfaces:**
- Produces: `ModelConfig` dataclass
- Produces: `CausalSelfAttention`, `FeedForward`, `TransformerBlock`, `TinyTransformerLM`
- Model forward: `TinyTransformerLM.forward(input_ids: torch.Tensor) -> torch.Tensor`
- Input shape: `[batch, sequence]`
- Output shape: `[batch, sequence, vocab_size]`

- [ ] **Step 1: Write failing model shape and causality tests**

```python
# tests/test_model.py
import torch

import train


def tiny_config():
    return train.ModelConfig(
        vocab_size=128,
        max_sequence_length=16,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        dropout=0.0,
    )


def test_model_returns_batch_sequence_vocabulary_logits():
    model = train.TinyTransformerLM(tiny_config())
    input_ids = torch.randint(0, 128, (2, 8))

    logits = model(input_ids)

    assert logits.shape == (2, 8, 128)


def test_causal_mask_prevents_future_tokens_affecting_earlier_logits():
    torch.manual_seed(0)
    model = train.TinyTransformerLM(tiny_config()).eval()
    original = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed_future = torch.tensor([[1, 2, 3, 99, 98, 97]])

    with torch.no_grad():
        original_logits = model(original)
        changed_logits = model(changed_future)

    torch.testing.assert_close(
        original_logits[:, :3],
        changed_logits[:, :3],
        atol=1e-6,
        rtol=1e-6,
    )
```

- [ ] **Step 2: Run tests and verify failure**

```bash
pytest tests/test_model.py -v
```

Expected: fails because model classes do not exist.

- [ ] **Step 3: Implement configuration and causal attention**

```python
from dataclasses import dataclass

import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    max_sequence_length: int = 128
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, sequence, width = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch, sequence, self.n_heads, self.head_dim
            ).transpose(1, 2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attention = attention.transpose(1, 2).contiguous().view(batch, sequence, width)
        return self.out_proj(attention)
```

- [ ] **Step 4: Implement the feed-forward block and full model**

```python
class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff, bias=False),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.ffn_norm = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class TinyTransformerLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(
            config.max_sequence_length, config.d_model
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence].")
        _, sequence = input_ids.shape
        if sequence > self.config.max_sequence_length:
            raise ValueError(
                f"Input sequence length {sequence} exceeds model context "
                f"length {self.config.max_sequence_length}."
            )

        positions = torch.arange(sequence, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))
```

- [ ] **Step 5: Run model tests**

```bash
pytest tests/test_model.py -v
```

Expected: 2 passed.

- [ ] **Step 6: Commit**

```bash
git add train.py tests/test_model.py
git commit -m "feat: add causal tiny transformer"
```

---

### Task 5: Finite Loss, Backward, and One Optimiser Step

**Files:**
- Modify: `train.py`
- Create: `tests/test_training.py`
- Modify: `README.md`

**Interfaces:**
- Produces: `causal_lm_loss(logits, labels) -> torch.Tensor`
- Produces: `train_step(model, batch, optimizer, device) -> float`
- Produces: CLI command `python train.py step`

- [ ] **Step 1: Write failing training tests**

```python
# tests/test_training.py
import torch

import train


def model_and_batch():
    config = train.ModelConfig(
        vocab_size=32,
        max_sequence_length=8,
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_ff=32,
        dropout=0.0,
    )
    model = train.TinyTransformerLM(config)
    input_ids = torch.randint(0, 32, (2, 8))
    labels = torch.randint(0, 32, (2, 8))
    return model, (input_ids, labels)


def test_causal_lm_loss_is_scalar_and_finite():
    model, (input_ids, labels) = model_and_batch()
    loss = train.causal_lm_loss(model(input_ids), labels)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_train_step_updates_at_least_one_parameter():
    model, batch = model_and_batch()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = [parameter.detach().clone() for parameter in model.parameters()]

    loss = train.train_step(model, batch, optimizer, torch.device("cpu"))

    assert loss > 0
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.parameters())
    )
```

- [ ] **Step 2: Run tests and verify failure**

```bash
pytest tests/test_training.py -v
```

Expected: fails because loss and train-step functions do not exist.

- [ ] **Step 3: Implement loss and one-step training**

```python
def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.shape[:2] != labels.shape:
        raise ValueError(
            f"Logits leading shape {logits.shape[:2]} does not match "
            f"labels shape {labels.shape}."
        )
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))


def train_step(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    input_ids, labels = (tensor.to(device) for tensor in batch)
    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids)
    loss = causal_lm_loss(logits, labels)

    if not torch.isfinite(loss):
        raise FloatingPointError(f"Training loss is not finite: {loss.item()}")

    loss.backward()
    finite_gradient_found = any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    if not finite_gradient_found:
        raise FloatingPointError("No finite model gradient was produced.")

    optimizer.step()
    return float(loss.detach())
```

- [ ] **Step 4: Run training tests**

```bash
pytest tests/test_training.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Implement the one-A100 `step` stage**

Use:

```python
sequence_length = 128
batch_size = 8
config = ModelConfig(
    vocab_size=len(tokenizer),
    max_sequence_length=sequence_length,
    d_model=256,
    n_heads=8,
    n_layers=4,
    d_ff=1024,
    dropout=0.0,
)
```

Load at most 128 stories and at most 200,000 tokens, build a `DataLoader`, move the model to CUDA, run one `train_step`, then print:

```text
input shape
logits shape
loss
one representative gradient norm
allocated CUDA memory in MiB
peak allocated CUDA memory in MiB
```

- [ ] **Step 6: Run the A100 one-step check**

```bash
CUDA_VISIBLE_DEVICES=0 python train.py step
```

Expected: finite loss, logits shape `[8, 128, 50257]`, a finite non-zero gradient norm, and CUDA memory statistics.

- [ ] **Step 7: Document and commit**

```bash
git add train.py tests/test_training.py README.md
git commit -m "feat: add one-step causal language-model training"
```

---

### Task 6: Small-Subset Overfit Training Loop

**Files:**
- Modify: `train.py`
- Modify: `tests/test_training.py`
- Modify: `README.md`

**Interfaces:**
- Produces: `fit(model, dataloader, optimizer, device, steps, log_every) -> list[float]`
- Produces: CLI command `python train.py train`

- [ ] **Step 1: Write a failing deterministic overfit test**

```python
def test_fit_reduces_loss_on_repeated_tiny_batch():
    torch.manual_seed(0)
    config = train.ModelConfig(
        vocab_size=16,
        max_sequence_length=6,
        d_model=24,
        n_heads=4,
        n_layers=1,
        d_ff=48,
        dropout=0.0,
    )
    model = train.TinyTransformerLM(config)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]]).repeat(4, 1)
    labels = torch.tensor([[2, 3, 4, 5, 6, 7]]).repeat(4, 1)
    dataloader = [(input_ids, labels)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-2)

    losses = train.fit(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        device=torch.device("cpu"),
        steps=60,
        log_every=0,
    )

    assert losses[-1] < losses[0] * 0.35
```

- [ ] **Step 2: Run the test and verify failure**

```bash
pytest tests/test_training.py::test_fit_reduces_loss_on_repeated_tiny_batch -v
```

Expected: fails because `fit` does not exist.

- [ ] **Step 3: Implement a finite-step dataloader loop**

```python
from itertools import cycle


def fit(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    steps: int,
    log_every: int,
) -> list[float]:
    if steps <= 0:
        raise ValueError("steps must be positive.")

    losses: list[float] = []
    batches = cycle(dataloader)
    for step_index in range(1, steps + 1):
        loss = train_step(model, next(batches), optimizer, device)
        losses.append(loss)
        if log_every > 0 and step_index % log_every == 0:
            print(f"step={step_index:04d} loss={loss:.4f}")
    return losses
```

- [ ] **Step 4: Run all CPU tests**

```bash
pytest -v
```

Expected: all tests pass, including a substantial loss reduction in the tiny deterministic overfit case.

- [ ] **Step 5: Implement the real TinyStories training stage**

The `train` stage must:

```text
- use one A100 selected by CUDA_VISIBLE_DEVICES;
- load 512 TinyStories examples;
- cap the token dataset at 1,000,000 tokens;
- use sequence_length=128 and batch_size=16;
- use the Task 5 model configuration;
- use AdamW with learning_rate=3e-4 and weight_decay=0.1;
- train for 1,000 steps;
- print loss every 20 steps;
- print first loss, final loss, elapsed seconds, tokens/second, and peak CUDA memory;
- raise an error when final loss is not lower than first loss.
```

- [ ] **Step 6: Run the one-A100 overfit experiment**

```bash
CUDA_VISIBLE_DEVICES=0 python train.py train
```

Expected: clear loss decline over 1,000 steps. The exact final value is hardware/data dependent, but it must be lower than the first loss and remain finite.

- [ ] **Step 7: Document and commit**

```bash
git add train.py tests/test_training.py README.md
git commit -m "feat: overfit a small TinyStories subset"
```

---

### Task 7: Autoregressive Story Generation

**Files:**
- Modify: `train.py`
- Create: `tests/test_generation.py`
- Modify: `README.md`

**Interfaces:**
- Produces: `generate(model, input_ids, max_new_tokens, temperature=1.0, top_k=None) -> torch.Tensor`
- Produces: `generate_text(model, tokenizer, prompt, device, max_new_tokens) -> str`
- Extends `train` stage to print a generated sample after training.
- Produces: CLI command `python train.py generate` for a quick untrained-model smoke test only.

- [ ] **Step 1: Write failing generation tests**

```python
# tests/test_generation.py
import pytest
import torch

import train


def build_model(max_sequence_length=8):
    config = train.ModelConfig(
        vocab_size=20,
        max_sequence_length=max_sequence_length,
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_ff=32,
        dropout=0.0,
    )
    return train.TinyTransformerLM(config).eval()


def test_generate_appends_requested_number_of_tokens():
    torch.manual_seed(0)
    model = build_model(max_sequence_length=8)
    prompt = torch.tensor([[1, 2, 3]])

    output = train.generate(model, prompt, max_new_tokens=4, temperature=0.0)

    assert output.shape == (1, 7)
    assert torch.equal(output[:, :3], prompt)


def test_generate_rejects_sequence_beyond_context_length():
    model = build_model(max_sequence_length=4)
    prompt = torch.tensor([[1, 2, 3]])

    with pytest.raises(ValueError, match="exceed model context"):
        train.generate(model, prompt, max_new_tokens=2)
```

- [ ] **Step 2: Run tests and verify failure**

```bash
pytest tests/test_generation.py -v
```

Expected: fails because `generate` does not exist.

- [ ] **Step 3: Implement greedy and temperature sampling**

```python
@torch.no_grad()
def generate(
    model: TinyTransformerLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> torch.Tensor:
    model.eval()
    if input_ids.ndim != 2 or input_ids.size(0) != 1:
        raise ValueError("Generation currently expects input_ids shape [1, sequence].")
    if input_ids.size(1) + max_new_tokens > model.config.max_sequence_length:
        raise ValueError("Requested generation would exceed model context length.")

    output = input_ids
    for _ in range(max_new_tokens):
        next_token_logits = model(output)[:, -1, :]
        if temperature == 0.0:
            next_token = next_token_logits.argmax(dim=-1, keepdim=True)
        else:
            scaled = next_token_logits / temperature
            if top_k is not None:
                values, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                cutoff = values[:, -1].unsqueeze(-1)
                scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
            probabilities = torch.softmax(scaled, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
        output = torch.cat((output, next_token), dim=1)
    return output
```

- [ ] **Step 4: Implement text wrapper**

```python
def generate_text(
    model: TinyTransformerLM,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
) -> str:
    prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    output_ids = generate(
        model,
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_k=50,
    )
    return tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True)
```

- [ ] **Step 5: Run all tests**

```bash
pytest -v
```

Expected: all tests pass.

- [ ] **Step 6: Print a story sample after real training**

At the end of the `train` stage, run:

```python
sample = generate_text(
    model=model,
    tokenizer=tokenizer,
    prompt="Once upon a time",
    device=device,
    max_new_tokens=64,
)
print("\nGenerated sample:\n", sample)
```

The separate `generate` CLI stage should construct an untrained model and run only a shape/smoke check, clearly printing that meaningful text requires the `train` stage because checkpointing is intentionally out of scope.

- [ ] **Step 7: Run the final A100 milestone**

```bash
CUDA_VISIBLE_DEVICES=0 python train.py train
```

Expected:

```text
- finite and clearly decreasing loss;
- no shape, CUDA, or context-length error;
- a decoded continuation beginning with "Once upon a time";
- continuation shows at least local word/story patterns, even if quality is rough.
```

- [ ] **Step 8: Document and commit**

```bash
git add train.py tests/test_generation.py README.md
git commit -m "feat: generate TinyStories continuations"
```

---

### Task 8: First-Milestone Verification and Cleanup

**Files:**
- Modify: `README.md`
- Modify: `train.py` only when verification reveals a concrete issue.

**Interfaces:**
- Final commands: `pytest -v`, `python train.py data`, `CUDA_VISIBLE_DEVICES=0 python train.py env`, `CUDA_VISIBLE_DEVICES=0 python train.py step`, `CUDA_VISIBLE_DEVICES=0 python train.py train`

- [ ] **Step 1: Run the complete CPU test suite**

```bash
pytest -v
```

Expected: all tests pass.

- [ ] **Step 2: Run all manual stages in order**

```bash
python train.py data
CUDA_VISIBLE_DEVICES=0 python train.py env
CUDA_VISIBLE_DEVICES=0 python train.py step
CUDA_VISIBLE_DEVICES=0 python train.py train
```

Expected: each stage completes with the outputs and checks defined in prior tasks.

- [ ] **Step 3: Verify the milestone against the design**

Confirm all five gates:

```text
1. TinyStories and GPT-2 tokenizer load successfully.
2. Causal inputs and labels are shifted correctly.
3. Model logits have [batch, sequence, vocabulary] shape and pass the causality test.
4. Backward produces finite gradients and the small subset loss decreases.
5. "Once upon a time" produces a decoded continuation after training.
```

- [ ] **Step 4: Update README with the exact successful environment and observed output**

Record:

```text
- Python version;
- PyTorch version;
- CUDA version;
- GPU name;
- first and final training loss;
- training elapsed time;
- tokens/second;
- peak allocated CUDA memory;
- one generated sample.
```

- [ ] **Step 5: Commit the verified milestone**

```bash
git add README.md train.py
git commit -m "docs: record verified single-GPU milestone"
```

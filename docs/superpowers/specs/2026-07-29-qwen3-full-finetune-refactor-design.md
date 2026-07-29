# Qwen3 Full-Finetune Refactor Design

## Purpose

Refactor this repository from a single-file Tiny Transformer learning scaffold into a small but real training-infra project centered on full finetuning `Qwen/Qwen3-4B`.

The immediate goal is a clean single-GPU full-finetune baseline. That baseline becomes the reference implementation for later AMP, hand-written DDP, profiling, activation checkpointing, tensor parallelism, pipeline parallelism, ZeRO, FSDP, and eventually MoE expert parallelism.

## Model Direction

The main training model is `Qwen/Qwen3-4B` from Hugging Face.

Tiny self-written models are not the main path. A tiny model may still be used in tests or quick sanity checks when downloading or loading Qwen is unnecessary.

## First Refactor Scope

The refactor should create a lightweight package structure without adding heavyweight framework machinery.

```text
train.py
tiny_train/
  __init__.py
  cli.py
  config.py
  data.py
  metrics.py
  model.py
  trainer.py
  utils.py
tests/
  test_config.py
  test_data.py
  test_trainer.py
```

`train.py` stays as a thin compatibility entrypoint and delegates to `tiny_train.cli.main()`.

## Module Responsibilities

`tiny_train.config` defines `TrainConfig` as the single source of default runtime choices, including model name, sequence length, micro batch size, learning rate, number of steps, dtype, dataset settings, and logging cadence.

`tiny_train.model` loads the Hugging Face tokenizer and `AutoModelForCausalLM`. The initial implementation targets `Qwen/Qwen3-4B`, uses BF16 by default on CUDA, enables full-parameter training, and disables generation cache during training.

`tiny_train.data` owns text loading, tokenization, fixed-length causal-language-model examples, and DataLoader construction. The first version may support TinyStories and small local text files. Labels are the same token stream shifted by one position, with padding ignored by loss when batching requires padding.

`tiny_train.trainer` owns the single-GPU training loop: move batches to device, forward, compute loss, backward, optimizer step, finite-loss checks, and metric reporting. It should not include DDP, activation checkpointing, checkpoint save/resume, or profiler logic in the first refactor.

`tiny_train.metrics` computes step timing, tokens per second, GPU allocated memory, GPU peak memory, and simple loss summaries.

`tiny_train.utils` owns device detection, seed setup, dtype resolution, environment printing, and clear setup errors.

`tiny_train.cli` exposes the runnable stages.

## CLI Stages

The first refactored CLI should support:

```bash
python train.py env
python train.py data
python train.py train
```

`env` prints Python, PyTorch, CUDA, GPU, BF16 support, and the selected model name.

`data` loads a small sample, tokenizes it with the Qwen tokenizer, builds causal examples, and prints enough shape and token information to verify that the data path is correct.

`train` runs a short single-GPU full finetune smoke run with `Qwen/Qwen3-4B`. Defaults should be conservative: sequence length 512, micro batch size 1, and a small step count such as 20. The command prints loss, tokens per second, elapsed time, and CUDA memory stats.

## Default Training Configuration

The first baseline defaults are:

```text
model_name = Qwen/Qwen3-4B
full_finetune = true
dtype = bf16 on CUDA
sequence_length = 512
micro_batch_size = 1
steps = 20
learning_rate = 1e-5
weight_decay = 0.1
optimizer = AdamW
dataset = TinyStories by default, local text file optional
```

The defaults optimize for a reliable first full-finetune run on one A100 80 GB rather than high utilization.

## Error Handling

The code should fail clearly when CUDA is unavailable for training, the tokenizer or model cannot be downloaded, the dataset cannot be loaded, the sequence length is invalid, model output has an unexpected shape, or loss becomes NaN or infinite.

The `data` stage should not require CUDA. The `train` stage should require CUDA because this project targets GPU training infra.

## Testing Strategy

Unit tests should avoid downloading `Qwen/Qwen3-4B`.

Tests should cover:

- config defaults and validation;
- causal example construction and fixed-shape batches with fake tokenizers;
- trainer step behavior with a tiny local `torch.nn.Module`;
- finite loss and parameter update checks.

Manual integration runs on the A100 validate the real Qwen path:

```bash
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py env
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py data
/opt/homebrew/Caskroom/miniconda/base/envs/twinkle/bin/python train.py train
```

## Deferred Work

The first refactor intentionally defers:

- AMP/GradScaler abstractions;
- hand-written DDP;
- profiler integration;
- activation checkpointing;
- checkpoint save/resume;
- tensor parallelism;
- pipeline parallelism;
- ZeRO/FSDP;
- MoE and expert parallelism.

Each later capability should be added as a measurable layer on top of the single-GPU full-finetune baseline.

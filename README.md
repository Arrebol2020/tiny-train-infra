# Tiny Train Infra

A step-by-step project for learning large-model training infrastructure with a
real full-finetune baseline.

The current mainline target is `Qwen/Qwen3-4B` full finetuning on one A100. Tiny
local models are used only for unit tests and sanity checks.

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

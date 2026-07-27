# Tiny Train Infra

A step-by-step project for learning how a language-model training runtime is
built, observed, tested, and later extended to distributed training.

## Setup

Create and activate a Python environment. Install a CUDA-enabled PyTorch build
appropriate for the A100 machine, then install the remaining dependencies:

```bash
pip install datasets transformers pytest
```

Verify the environment:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py env
```

Expected output includes the PyTorch version, CUDA runtime version, GPU name,
and whether BF16 is supported.

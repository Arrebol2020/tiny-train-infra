# Tiny Transformer Training Project — Design

## 1. Purpose

Build a small, understandable language-model training project from an empty directory. The first milestone is a single-GPU program that trains a self-written Tiny Transformer on TinyStories with the GPT-2 tokenizer and can generate a short story from a prompt.

The project is intentionally developed in small, verifiable steps. Distributed training, checkpointing infrastructure, profiling, and engineering refactors are postponed until the basic training path is correct.

## 2. User and Environment

- User already understands ordinary Python, `torch.nn.Module`, and basic PyTorch training loops.
- Hardware: NVIDIA A100 80 GB; four GPUs are available, and multi-node execution may be available later.
- Initial execution: one A100 only.
- Initial workspace: a new empty directory.

## 3. First Milestone

The first milestone is complete when all of the following are true:

1. TinyStories text can be loaded and tokenised with the GPT-2 tokenizer.
2. A self-written causal Transformer can run forward and backward on one A100.
3. Training loss decreases clearly on a small controlled subset.
4. Given the prompt `Once upon a time`, the model can autoregressively generate a short passage that shows basic story structure.

The generated text does not need to match a pretrained language model. It only needs to demonstrate that the model, data pipeline, loss, and generation logic are connected correctly.

## 4. Initial Project Shape

The first runnable version uses one Python file so that all data flow remains visible:

```text
tiny-train-infra/
├── train.py
├── requirements.txt
├── README.md
└── docs/
    └── superpowers/
        └── specs/
```

The single-file implementation will later be refactored into separate data, model, training, and generation modules, but only after the first milestone passes.

## 5. Data Flow

```text
TinyStories text
    -> GPT-2 tokenizer
    -> token sequences
    -> fixed-length causal-language-model examples
    -> input_ids and shifted labels
    -> Tiny Transformer
    -> next-token cross-entropy loss
    -> backward
    -> optimiser step
```

For a token sequence:

```text
[12, 35, 81, 46, 93, 20]
```

with training length 5:

```text
input_ids = [12, 35, 81, 46, 93]
labels    = [35, 81, 46, 93, 20]
```

The model learns to predict each next token from all preceding tokens.

## 6. Model Design

The first model is a small decoder-only causal Transformer with:

- token embeddings;
- positional information;
- repeated pre-normalisation Transformer blocks;
- causal multi-head self-attention;
- feed-forward network;
- residual connections;
- final normalisation;
- language-model output projection.

The initial model should be deliberately small enough for rapid iteration and debugging. Exact hyperparameters will be selected during implementation, but the model should remain in the tens-of-millions-of-parameters range or smaller for the first run.

The implementation should favour clarity over maximum performance. It may use PyTorch attention primitives initially, provided causal masking and tensor shapes remain explicit and understandable.

## 7. Training Design

The first training loop contains only the essential sequence:

```text
load batch
-> zero gradients
-> forward
-> compute causal LM loss
-> backward
-> optimiser step
-> print metrics
```

Initial exclusions:

- DDP;
- FSDP or ZeRO;
- tensor or pipeline parallelism;
- gradient accumulation;
- checkpoint save/resume;
- learning-rate scheduler;
- automatic configuration files;
- production logging systems;
- extensive mixed-precision abstraction.

These are intentionally excluded to keep the first failure surface small.

## 8. Generation Design

After training, the same model will generate tokens autoregressively:

1. Tokenise a prompt.
2. Run the model on the current token sequence.
3. Select the next token from the final-position logits.
4. Append the token.
5. Repeat until the generation limit or end token.
6. Decode tokens back to text.

The first version may support greedy decoding or temperature sampling. More advanced sampling is out of scope.

## 9. Error Handling

The initial program should fail clearly when:

- CUDA is unavailable;
- the dataset or tokenizer cannot be downloaded;
- an input sequence exceeds the model context length;
- tensor shapes are inconsistent;
- loss becomes NaN or infinite.

Errors should report the failing stage rather than silently continuing.

## 10. Verification Strategy

The first milestone uses progressive verification:

1. **Data check:** print one raw story, token IDs, input IDs, and labels.
2. **Shape check:** confirm logits have shape `[batch, sequence, vocabulary]`.
3. **Backward check:** confirm at least one model parameter receives a finite gradient.
4. **Overfit check:** train on a very small subset and verify loss falls substantially.
5. **Generation check:** generate from `Once upon a time` and inspect whether output has learned local language and story patterns.

The small-subset overfit test is the primary correctness gate. A model that cannot overfit a tiny dataset should not be scaled up.

## 11. Step-by-Step Implementation Order

Implementation will proceed in small increments, with the user running each step before the next is added:

1. Create the empty project and verify PyTorch/CUDA.
2. Load GPT-2 tokenizer and inspect one TinyStories example.
3. Convert text into shifted causal-LM training examples.
4. Implement token and positional embeddings.
5. Implement one causal self-attention block and verify shapes.
6. Assemble the Tiny Transformer.
7. Compute one forward loss.
8. Run one backward and optimiser step.
9. Add a short training loop and overfit a small subset.
10. Add autoregressive generation.
11. Only after success, refactor into multiple modules.

## 12. Later Evolution

After the first milestone, the same project will evolve in this order:

```text
single-file learning version
-> modular single-GPU trainer
-> checkpointing and observability
-> Hugging Face/Qwen model replacement
-> four-GPU DDP
-> ZeRO/FSDP
-> tensor parallelism
-> multi-node profiling and reliability
```

The project should preserve correctness tests at each stage so that new infrastructure can be compared against the original single-GPU reference.

## 13. Non-Goals for the First Milestone

The first milestone will not attempt to:

- reproduce GPT-2 or Qwen quality;
- train on the full TinyStories corpus for a long period;
- maximise A100 utilisation;
- implement custom CUDA or Triton kernels;
- build a production training platform;
- support elastic or fault-tolerant distributed execution.

These would obscure the basic training path and are deferred deliberately.

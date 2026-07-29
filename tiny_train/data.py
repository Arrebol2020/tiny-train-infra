from __future__ import annotations

from pathlib import Path

import torch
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
            raise ValueError(
                f"Not enough tokens to build one sequence of length {sequence_length}."
            )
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
        return [
            block.strip()
            for block in text.split("\n\n")
            if block.strip()
        ][: config.max_examples]

    try:
        from datasets import load_dataset

        return load_hf_texts(config, load_dataset)
    except Exception as exc:
        raise RuntimeError(f"Failed to load dataset {config.dataset_name!r}.") from exc


def load_hf_texts(config: TrainConfig, load_dataset_fn) -> list[str]:
    dataset = load_dataset_fn(
        config.dataset_name,
        split=config.dataset_split,
        streaming=True,
    )
    texts: list[str] = []
    for row in dataset:
        texts.append(str(row[config.text_field]))
        if len(texts) >= config.max_examples:
            break
    return texts


def build_dataloader(
    dataset: Dataset,
    config: TrainConfig,
    shuffle: bool = True,
    sampler=None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.micro_batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=config.num_workers,
    )

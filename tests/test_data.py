import torch

from tiny_train import data as data_lib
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
        texts=["1 2 3 4 5 6", "7 8 9 10"],
        tokenizer=FakeTokenizer(),
        sequence_length=3,
    )

    assert len(dataset) == 3
    first = dataset[0]
    assert torch.equal(first["input_ids"], torch.tensor([1, 2, 3]))
    assert torch.equal(first["labels"], torch.tensor([2, 3, 4]))


def test_build_dataloader_returns_batch_dict():
    config = TrainConfig(sequence_length=3, micro_batch_size=2, max_tokens=32)
    dataset = CausalTokenDataset(
        ["1 2 3 4 5 6 7 8"],
        FakeTokenizer(),
        sequence_length=3,
    )
    dataloader = build_dataloader(dataset, config, shuffle=False)

    batch = next(iter(dataloader))

    assert set(batch) == {"input_ids", "labels"}
    assert batch["input_ids"].shape == (2, 3)
    assert batch["labels"].shape == (2, 3)


def test_build_dataloader_accepts_sampler():
    config = TrainConfig(sequence_length=3, micro_batch_size=2, max_tokens=32)
    dataset = CausalTokenDataset(
        ["1 2 3 4 5 6 7 8"],
        FakeTokenizer(),
        sequence_length=3,
    )
    sampler = torch.utils.data.SequentialSampler(dataset)

    dataloader = build_dataloader(dataset, config, shuffle=False, sampler=sampler)

    assert dataloader.sampler is sampler


def test_load_hf_texts_uses_streaming_and_takes_only_requested_examples():
    calls = []

    def fake_load_dataset(name, split, streaming):
        calls.append((name, split, streaming))
        return iter([{"text": "alpha"}, {"text": "beta"}, {"text": "gamma"}])

    config = TrainConfig(max_examples=2)

    texts = data_lib.load_hf_texts(config, fake_load_dataset)

    assert texts == ["alpha", "beta"]
    assert calls == [("roneneldan/TinyStories", "train", True)]

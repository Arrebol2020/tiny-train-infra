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

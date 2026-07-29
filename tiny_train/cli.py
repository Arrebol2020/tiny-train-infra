from __future__ import annotations

import argparse

import torch

from tiny_train.config import TrainConfig
from tiny_train.data import CausalTokenDataset, build_dataloader, load_texts
from tiny_train.distributed import cleanup_distributed, setup_distributed
from tiny_train.model import count_trainable_parameters, load_model, load_tokenizer
from tiny_train.trainer import fit
from tiny_train.utils import environment_lines, require_cuda, resolve_dtype, set_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["env", "data", "train"])
    parser.add_argument("--model-name", default=TrainConfig.model_name)
    parser.add_argument("--steps", type=int, default=TrainConfig.steps)
    parser.add_argument("--sequence-length", type=int, default=TrainConfig.sequence_length)
    parser.add_argument("--micro-batch-size", type=int, default=TrainConfig.micro_batch_size)
    parser.add_argument("--local-text-path", default=TrainConfig.local_text_path)
    parser.add_argument("--max-examples", type=int, default=TrainConfig.max_examples)
    parser.add_argument("--max-tokens", type=int, default=TrainConfig.max_tokens)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-dir", default=TrainConfig.profile_dir)
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        model_name=args.model_name,
        steps=args.steps,
        sequence_length=args.sequence_length,
        micro_batch_size=args.micro_batch_size,
        local_text_path=args.local_text_path,
        max_examples=args.max_examples,
        max_tokens=args.max_tokens,
        profile=args.profile,
        profile_dir=args.profile_dir,
    )


def run_env(config: TrainConfig) -> None:
    for line in environment_lines(config):
        print(line)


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


def run_train(config: TrainConfig) -> None:
    context = setup_distributed()
    device = context.device if context.is_distributed else require_cuda()
    torch_dtype = resolve_dtype(config.dtype, device)
    set_seed(config.seed + context.rank)
    try:
        tokenizer = load_tokenizer(config.model_name)
        texts = load_texts(config)
        dataset = CausalTokenDataset(
            texts=texts,
            tokenizer=tokenizer,
            sequence_length=config.sequence_length,
            max_tokens=config.max_tokens,
        )
        sampler = None
        if context.is_distributed:
            sampler = torch.utils.data.DistributedSampler(
                dataset,
                num_replicas=context.world_size,
                rank=context.rank,
                shuffle=True,
                drop_last=False,
            )
        dataloader = build_dataloader(
            dataset,
            config,
            shuffle=sampler is None,
            sampler=sampler,
        )
        model = load_model(config, device=device, torch_dtype=torch_dtype)
        trainable_parameters = count_trainable_parameters(model)
        if context.is_distributed:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[context.local_rank],
            )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        if context.is_main_process:
            mode = (
                f"ddp world_size={context.world_size}"
                if context.is_distributed
                else "single process"
            )
            print(f"mode: {mode}")
            print(f"trainable parameters: {trainable_parameters:,}")
            print(f"dataset windows: {len(dataset)}")
        result = fit(
            model,
            dataloader,
            optimizer,
            device,
            config,
            log=context.is_main_process,
            tokens_per_step_multiplier=context.world_size,
            profile_rank=context.rank,
        )
        if context.is_main_process:
            first_loss = result.losses[0]
            final_loss = result.losses[-1]
            tokens_per_second = result.total_tokens / max(result.elapsed_seconds, 1e-12)
            average_forward = sum(
                metrics.forward_seconds for metrics in result.step_metrics
            ) / len(result.step_metrics)
            average_backward = sum(
                metrics.backward_seconds for metrics in result.step_metrics
            ) / len(result.step_metrics)
            average_optimizer = sum(
                metrics.optimizer_seconds for metrics in result.step_metrics
            ) / len(result.step_metrics)
            print(f"first loss: {first_loss:.4f}")
            print(f"final loss: {final_loss:.4f}")
            print(f"elapsed seconds: {result.elapsed_seconds:.2f}")
            print(f"tokens/s: {tokens_per_second:.1f}")
            print(f"avg forward seconds: {average_forward:.3f}")
            print(f"avg backward seconds: {average_backward:.3f}")
            print(f"avg optimizer seconds: {average_optimizer:.3f}")
            if result.peak_memory_mib is not None:
                print(f"peak CUDA memory MiB: {result.peak_memory_mib:.1f}")
            if result.profile_trace_path is not None:
                print(f"profile trace: {result.profile_trace_path}")
    finally:
        cleanup_distributed()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = config_from_args(args)
    if args.stage == "env":
        run_env(config)
        return
    if args.stage == "data":
        run_data(config)
        return
    if args.stage == "train":
        run_train(config)
        return
    raise NotImplementedError(f"Stage {args.stage!r} is not implemented yet.")

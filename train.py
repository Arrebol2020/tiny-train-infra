from __future__ import annotations

import argparse

import torch


def require_cuda() -> torch.device:
    """Return the CUDA device or fail with a clear setup message."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this project. Run it on the A100 machine "
            "and verify that the CUDA-enabled PyTorch build is installed."
        )
    return torch.device("cuda")


def print_environment(device: torch.device) -> None:
    """Print the minimum environment information needed for debugging."""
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

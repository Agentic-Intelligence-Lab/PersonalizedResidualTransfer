import argparse
from pathlib import Path

import torch

from .data import KINDS
from .run import execute


def main():
    parser = argparse.ArgumentParser(description="Personalized Residual Transfer")
    parser.add_argument("command", choices=("train", "predict"))
    parser.add_argument("--dataset", choices=(*KINDS, "custom"), required=True)
    parser.add_argument(
        "--data", type=Path, required=True, help="Root with fit/prb and evaluation/prb"
    )
    parser.add_argument("--size", choices=("0.8B", "4B", "llama-3B", "llama-8B"), required=True)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Local directory of the original pretrained weights",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bundle", type=Path, help="Local PRT checkpoint folder for registered full ABC prediction"
    )
    parser.set_defaults(arm="ABC", method="r640")
    parser.add_argument(
        "--custom", action="store_true", help="Accept a different roster in the same format"
    )
    parser.add_argument(
        "--plan-queries",
        action="store_true",
        help="Plan source-purged fit cohorts from the blind roster",
    )
    parser.add_argument(
        "--offload-kv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Store frozen key/value rows in host RAM",
    )
    parser.add_argument(
        "--features", type=Path, help="Verified directory created by python -m prt.freeze"
    )
    args = parser.parse_args()
    args.custom = args.custom or args.dataset == "custom"
    torch.set_num_threads(2)
    execute(args)


if __name__ == "__main__":
    main()

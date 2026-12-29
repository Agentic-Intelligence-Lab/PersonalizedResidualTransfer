"""Optional offline feature transfer between the encoding and fitting environments."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from . import data
from .data import require
from .encoder import extract, load_backbone
from .run import file_hash, version


def schema(kind, size, menus):
    return dict(dataset=kind, backbone=size, menus=data.digest(list(menus)), code=version()["code"])


def encode(folder, kind, size, menus, backbone):
    folder.mkdir(parents=True, exist_ok=False)
    bank = extract(*backbone, list(menus), size.endswith("0.8B"))
    path = folder / "features.safetensors"
    save_file({k: v.contiguous() for k, v in bank.items()}, path)
    meta = dict(schema(kind, size, menus), runtime=version(), sha256=file_hash(path))
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Encoded {len(menus)} ordered comparisons. Keep these files private.")


def read(folder, kind, size, menus):
    meta = json.loads((folder / "manifest.json").read_text())
    require(
        all(meta[k] == v for k, v in schema(kind, size, menus).items()),
        "Feature source, model or menu order mismatch",
    )
    path = folder / "features.safetensors"
    require(file_hash(path) == meta["sha256"], "Feature file differs from its receipt")
    return load_file(path, device="cpu"), data.digest(meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=data.KINDS)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--size", choices=("0.8B", "4B", "llama-3B", "llama-8B"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(__debug__ and not args.output.exists(), "Enable assertions and choose a new directory")
    torch.set_num_threads(2)
    _, menus = data.load(args.data, args.dataset, prediction=True, registered=True)
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA required")
    backbone = load_backbone(args.model, args.size, "cuda")
    encode(args.output, args.dataset, args.size, menus, backbone)


if __name__ == "__main__":
    main()

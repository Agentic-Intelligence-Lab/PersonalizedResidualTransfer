"""Compare two fresh CPU fits with and without staged frozen keys and values."""

import json
import tempfile
from pathlib import Path

import torch

from .tiny import run


def compare(root):
    paths = []
    for offload in (False, True):
        folder = root / ("host" if offload else "device")
        run(folder, small=False, llama=True, offload=offload)
        paths.append(folder / "run" / "ABC")
    direct, staged = [(path / "predictions.jsonl").read_bytes() for path in paths]
    assert direct == staged, "Staging changed output rows or margins"
    count = sum(len(json.loads(row)["chosen"]) for row in direct.splitlines())
    print(f"PASS identical margins and choices for {count} query-seed pairs")
    print("CPU implementation check only. GPU transfer time and memory use are not measured.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        compare(Path(tmp))

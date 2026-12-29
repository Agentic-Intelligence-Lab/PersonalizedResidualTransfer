"""Exercise feature handoff, fitted-model identity and cache checks on tiny inputs."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from prt import data, freeze
from prt.convert import convert
from prt.run import execute

from .portable import generate
from .tiny import backbone


def expect_failure(fn, contains):
    try:
        fn()
    except ValueError as exc:
        if contains not in str(exc):
            raise
    else:
        raise AssertionError("Failed to reject mismatched cached input")


def test(root):
    generate(root)
    convert(root / "episodes.jsonl", root / "data")
    size = "tiny-0.8B"
    _, menus = data.load(root / "data", "custom", prediction=True, registered=False)
    features = root / "features"
    freeze.encode(features, "custom", size, menus, backbone(True))
    expect_failure(
        lambda: freeze.read(features, "custom", size, list(reversed(menus))), "order mismatch"
    )
    outputs = []
    for folder, cache in (("inline", None), ("staged", features)):
        args = SimpleNamespace(
            command="train",
            method="r640",
            dataset="custom",
            custom=True,
            arm="ABC",
            size=size,
            data=root / "data",
            output=root / folder,
            plan_queries=True,
            features=cache,
        )
        execute(args, backbone(True))
        args.command = "predict"
        if cache:
            receipt = cache / "manifest.json"
            original = receipt.read_bytes()
            edited = json.loads(original)
            edited["runtime"]["torch"] += "-changed"
            receipt.write_text(json.dumps(edited))
            expect_failure(lambda: execute(args, backbone(True)), "changed after training")
            receipt.write_bytes(original)
        execute(args, backbone(True))
        outputs.append((args.output / "ABC/predictions.jsonl").read_bytes())
    assert outputs[0] == outputs[1], "Staged features changed the outputs"
    with (features / "features.safetensors").open("ab") as f:
        f.write(b"corrupted")
    expect_failure(lambda: freeze.read(features, "custom", size, menus), "differs from its receipt")
    print("PASS identical margins, choices, ordering and cache integrity checks")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp))

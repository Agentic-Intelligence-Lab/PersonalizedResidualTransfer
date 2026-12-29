"""A local worked example of the custom interface. No network, paper data or scores."""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from prt.convert import convert
from prt.run import execute
from prt.score import score

from .tiny import backbone


def sample(person, split):
    user = f"user-{person}"
    history = []
    for j in range(5):
        key = f"{user}-{split if j == 4 else 'past'}-{j}"
        context = f"request {person} topic {j} {'explain' if j % 2 else 'brief'}"
        responses = [f"short news from {person}", f"long story from {person} with extra detail {j}"]
        reverse = (person + j) % 3 == 0
        if reverse:
            responses.reverse()
        row = dict(key=key, source=key, context=context, responses=responses)
        chosen = int(bool(person % 2) ^ reverse)
        if j < 4:
            history.append(dict(**row, chosen=chosen))
    row.update(person=user, split=split, history=history)
    if split == "fit":
        row["chosen"] = chosen
    return row, dict(key=key, chosen=chosen)


def generate(root):
    root.mkdir(parents=True, exist_ok=True)
    with (
        (root / "episodes.jsonl").open("x") as episodes,
        (root / "answers.jsonl").open("x") as answers,
    ):
        for i in range(24):
            split = "fit" if i < 20 else "unseen"
            row, answer = sample(i, split)
            if i == 20:
                row["history"] = []
            if i == 21:
                row["history"] = row["history"][:1]
            episodes.write(json.dumps(row) + "\n")
            if split != "fit":
                answers.write(json.dumps(answer) + "\n")


def run(root):
    generate(root)
    summary = convert(root / "episodes.jsonl", root / "data")
    assert summary["unseen"]["targets"] == 4 and summary["seen"]["targets"] == 0
    args = SimpleNamespace(
        command="train",
        method="r640",
        dataset="custom",
        custom=True,
        arm="ABC",
        size="tiny-0.8B",
        data=root / "data",
        output=root / "run",
        plan_queries=True,
    )
    execute(args, backbone(True))
    args.command = "predict"
    execute(args, backbone(True))
    report = score(args.output, root / "answers.jsonl")
    assert set(report["groups"]) == {"all", "unseen"}
    assert report["groups"]["all"]["n"] == 4
    assert set(report["groups"]["all"]["arms"]) == {"ABC"}
    (root / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS custom import, planned cohorts, training, blind inference and scoring")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--keep", type=Path)
    p.add_argument("--example-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.example_only and not args.keep:
        p.error("Pass --keep PATH to save the example")
    with tempfile.TemporaryDirectory() as tmp:
        (generate if args.example_only else run)(args.keep or Path(tmp))

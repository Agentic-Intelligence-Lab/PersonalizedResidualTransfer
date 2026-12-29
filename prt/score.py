"""Score immutable predictions against an external, key-indexed answer file."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from .data import require
from .model import SEEDS
from .run import file_hash


def keyed(path):
    records = {}
    for number, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        row = json.loads(line)
        require(
            isinstance(row, dict) and isinstance(row.get("key"), str) and row["key"],
            f"{path.name}, row {number}: expected a non-empty key",
        )
        key = row["key"]
        require(key not in records, f"Duplicate key in {path.name}")
        records[key] = row
    require(records, f"No records in {path.name}")
    return records


def read_arm(folder):
    fit = json.loads((folder / "fit.json").read_text())
    receipt = json.loads((folder / "predictions.json").read_text())
    path = folder / "predictions.jsonl"
    require(
        fit["arm"] == folder.name
        and receipt["checkpoint"] == fit["weights"]
        and file_hash(path) == receipt["predictions"],
        "Prediction receipt mismatch",
    )
    require(fit["seeds"] == receipt["seeds"] == list(SEEDS), "Wrong seeds or seed order")
    records = keyed(path)
    require(len(records) == receipt["n"], "Wrong prediction count")
    for r in records.values():
        require(
            r["split"] in ("seen", "unseen")
            and len(r["margin"]) == len(SEEDS)
            and all(math.isfinite(x) for x in r["margin"])
            and all(type(y) is int for y in r["chosen"])
            and r["chosen"] == [int(x < 0) for x in r["margin"]],
            "Invalid choices or margins",
        )
    info = {k: fit[k] for k in ("dataset", "backbone", "method", "revision", "fit", "planned")}
    info.update(data=receipt["data"], feature_receipt=fit.get("feature_receipt"))
    return records, info, receipt["predictions"]


def summarize(records, answers, keys):
    metrics = {}
    for name, rows in records.items():
        hits = [sum(rows[k]["chosen"][j] == answers[k] for k in keys) for j in range(len(SEEDS))]
        percentages = [100 * n / len(keys) for n in hits]
        metrics[name] = dict(
            correct=hits,
            accuracy_pct=percentages,
            mean_pct=mean(percentages),
            sd_pp=stdev(percentages),
        )
    return dict(n=len(keys), arms=metrics)


def score(root, labels=None, source=None):
    records, info, checksum = read_arm(root / "ABC")
    rows = {"ABC": records}
    hashes = {"ABC": checksum}
    splits = {k: r["split"] for k, r in records.items()}
    require((labels is None) != (source is None), "Supply exactly one source of evaluation answers")
    if source is not None:
        from .public_score import public_answers

        truth, answer_hash = public_answers(source, info["dataset"], splits)
    else:
        truth = keyed(labels)
        answer_hash = file_hash(labels)
    require(truth.keys() == splits.keys(), "Answers must cover the exact blind roster")
    require(
        all(
            set(r) == {"key", "chosen"} and type(r["chosen"]) is int and r["chosen"] in (0, 1)
            for r in truth.values()
        ),
        "Expected key and chosen (0 or 1)",
    )
    targets = {k: r["chosen"] for k, r in truth.items()}
    groups = {"all": list(splits)}
    for role in ("seen", "unseen"):
        keys = [k for k, s in splits.items() if s == role]
        if keys:
            groups[role] = keys
    return dict(
        run=info,
        seeds=list(SEEDS),
        prediction_sha256=hashes,
        labels_sha256=answer_hash,
        groups={s: summarize(rows, targets, k) for s, k in groups.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    answers = parser.add_mutually_exclusive_group(required=True)
    answers.add_argument("--labels", type=Path)
    answers.add_argument("--source", type=Path, help="Original verified public dataset directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = score(args.run, args.labels, args.source)
    text = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

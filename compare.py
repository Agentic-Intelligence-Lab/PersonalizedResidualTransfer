"""Read four score reports for a backbone and audit each seed against archived counts."""

import argparse
import csv
import json
import statistics
from pathlib import Path

DATASETS = ("arena", "prism", "reddit", "energy")
SEEDS = (17, 29, 43)


def combine(files):
    reports = {}
    expected = None
    for file in files:
        record = json.loads(file.read_text())
        meta = record["run"]
        ds = meta["dataset"]
        all_scores = record["groups"]["all"]
        identity = (meta["backbone"], meta["revision"], sorted(all_scores["arms"]))
        if expected is None:
            expected = identity
        if identity != expected or meta["method"] != "r640" or tuple(record["seeds"]) != SEEDS:
            raise ValueError("Use the same R640 code revision, backbone, arms and seed order")
        if ds not in DATASETS or ds in reports:
            raise ValueError("Wrong or repeated dataset")
        reports[ds] = all_scores
    if set(reports) != set(DATASETS):
        raise ValueError("Use one score report per dataset")
    model, _, arms = expected
    with Path(__file__).with_name("reference.csv").open() as stream:
        refs = {
            (r["dataset"], int(r["seed"])): r
            for r in csv.DictReader(stream)
            if r["backbone"] == model
        }
    if len(refs) != 12:
        raise ValueError("No matching reference")
    results = {}
    for arm in arms:
        correct = [0] * 3
        total = 0
        differences = {}
        for ds in DATASETS:
            row = reports[ds]
            total += row["n"]
            delta = []
            for j, s in enumerate(SEEDS):
                ref = refs[ds, s]
                if row["n"] != int(ref["n"]) or not ref[arm]:
                    raise ValueError("Wrong dataset size or missing reference")
                n = row["arms"][arm]["correct"][j]
                correct[j] += n
                delta.append(n - int(ref[arm]))
            differences[ds] = delta
        pct = [100 * n / total for n in correct]
        results[arm] = dict(
            n=total,
            correct=correct,
            mean_pct=statistics.mean(pct),
            sd_pp=statistics.stdev(pct),
            new_minus_archived_counts=differences,
        )
    return dict(backbone=model, seeds=SEEDS, arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs=4)
    args = parser.parse_args()
    print(json.dumps(combine(args.reports), indent=2))

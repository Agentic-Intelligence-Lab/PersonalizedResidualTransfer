"""Compare complete R640 prediction vectors without evaluation answers or old PRT weights."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from prt.data import COUNTS, require
from prt.model import SEEDS
from prt.score import read_arm


def check(records, info, reference):
    require(info["method"] == "r640", "Expected R640 predictions")
    name = f"{info['backbone']}-{info['dataset']}"
    require(name in reference, "Unregistered dataset or backbone")
    result = {}
    for split, count in zip(("seen", "unseen"), COUNTS[info["dataset"]][1:], strict=True):
        rows = [r["chosen"] for r in records.values() if r["split"] == split]
        require(len(rows) == count, f"Wrong count for {name} {split}")
        digests = [sha256(bytes(r[i] for r in rows)).hexdigest() for i in range(len(SEEDS))]
        result[split] = {
            str(seed): got == expected
            for seed, got, expected in zip(SEEDS, digests, reference[name][split], strict=True)
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="+", help="Run directories containing ABC/")
    args = parser.parse_args()
    reference = json.loads(Path(__file__).with_name("decision_digests.json").read_text())
    passed = True
    for folder in args.run:
        rows, info, _ = read_arm(folder / "ABC")
        result = check(rows, info, reference)
        passed &= all(all(s.values()) for s in result.values())
        print(info["backbone"], info["dataset"], json.dumps(result))
    if not passed:
        raise SystemExit("At least one decision vector differs. Check runtime, data and ordering.")


if __name__ == "__main__":
    main()

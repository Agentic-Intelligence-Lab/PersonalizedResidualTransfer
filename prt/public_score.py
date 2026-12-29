"""Answer extraction for the stand-alone scorer, only for verified public archives."""

import json
from hashlib import file_digest, sha256

from .data import PINS, digest, require


def energy_answers(source, splits):
    """Read the separate answer archive only when scoring sealed predictions."""
    import pyarrow.parquet as pq

    from .prepare import SOURCES, energy

    table = energy(source)
    path = source / "answers/EnergyBridge-Pref.parquet"
    expected = SOURCES["energy"]["sha256"]["answers/EnergyBridge-Pref.parquet"]
    with path.open("rb") as f:
        checksum = file_digest(f, "sha256").hexdigest()
    require(checksum == expected, "Unrecognized EnergyBridge-Pref answer file")
    rows = pq.read_table(
        path, columns=["conversation_id", "user_id", "day", "chosen"], use_threads=False
    ).to_pylist()
    refs = {r["conversation_id"]: r for r in rows}
    require(len(refs) == len(rows) == 2000, "Expected 2,000 unique household choices")
    truth = {}
    for split in ("seen", "unseen"):
        for field in ("histories", "targets"):
            for row in table[split + "_" + field]:
                item = row if field == "histories" else row["target"]
                key = item["key"]
                actual = refs.pop(key, None)
                require(
                    actual is not None
                    and actual["user_id"] == item["person"]
                    and actual["day"] == item["ordinal"]
                    and type(actual["chosen"]) is int
                    and actual["chosen"] in (0, 1),
                    "Invalid answer key, day, household or choice",
                )
                if field == "histories":
                    require(actual["chosen"] == item["chosen"], "Historical choice mismatch")
                else:
                    require(splits.get(key) == split, "Household query split differs")
                    truth[key] = {"key": key, "chosen": actual["chosen"]}
    require(not refs and truth.keys() == splits.keys(), "Unexpected household roster")
    return truth, checksum


def public_answers(source, kind, splits):
    import pyarrow.parquet as pq

    from .prepare import SOURCES, personal_reward_bench, reddit

    if kind == "energy":
        return energy_answers(source, splits)
    require(kind in ("prism", "arena", "reddit"), "Use an external --labels file for this dataset")
    paths = {}
    for part, expected in SOURCES[kind]["parquet"].items():
        path = source / (part + ".parquet")
        with path.open("rb") as stream:
            require(
                file_digest(stream, "sha256").hexdigest() == expected,
                f"Source file mismatch: {path}",
            )
        paths[part] = path
    ordered = {}
    if kind == "reddit":
        table = reddit(paths)
        choices = pq.read_table(paths["validation"], columns=["choice", "split"], use_threads=False)
    else:
        table = personal_reward_bench(paths, kind, evaluation=ordered)
    answers = {}
    for split in ("seen", "unseen"):
        rows = table[split + "_targets"]
        payload = "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows
        ).encode()
        require(
            sha256(payload).hexdigest() == PINS["files"][f"{kind}_{split}_targets.jsonl"],
            "Public benchmark did not reconstruct the registered query order",
        )
        for r in rows:
            info = r["target"]
            key = info["key"]
            require(
                splits.get(key) == split and key not in answers, "Query mismatch in scoring data"
            )
            if kind == "reddit":
                i = info["row"]
                require(
                    info["part"] == "validation" and choices["split"][i].as_py() == "valid2",
                    "Invalid Reddit answer index",
                )
                answers[key] = dict(key=key, chosen=choices["choice"][i].as_py())
            else:
                answers[key] = ordered[key]
    return answers, digest(list(answers.values()))

"""Build training inputs and blind query files. No scoring files are generated."""

import argparse
import json
from collections import defaultdict
from hashlib import file_digest, sha256
from pathlib import Path

import pyarrow.parquet as pq

from .data import KINDS, PINS, require
from .reddit import reddit

SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())


def digest(text):
    return sha256(text.encode()).hexdigest()


def author_rows(path, kind, outer, *, evaluation=None):
    table = pq.read_table(
        path, columns=["user_id", "conversation_id", "context", "chosen", "rejected", "split"]
    )
    for index, row in enumerate(table.to_pylist()):
        name = row["conversation_id"]
        key = digest(f"{kind}|{outer}|{index}|{name}")
        person = digest(f"{kind}|{row['user_id']}")
        session = digest(f"{person}|{name}")
        first = int(key[-2:], 16) % 2 == 0
        responses = [row[k]["content"] for k in ("chosen", "rejected")]
        if not first:
            responses.reverse()
        context = "\n".join(f"{turn['role'].title()}: {turn['content']}" for turn in row["context"])
        item = dict(
            key=key,
            person=person,
            session=session,
            source_index=index,
            inner=row["split"],
            context=context,
            responses=responses,
        )
        # The upstream schema supplies ordered answers. Strip test choices when restoring display order.
        if row["split"] != "test":
            item["chosen"] = int(not first)
        elif evaluation is not None:
            evaluation[key] = dict(key=key, chosen=int(not first))
        yield item


def personal_reward_bench(paths, kind, *, evaluation=None):
    groups = {
        part: list(author_rows(path, kind, part, evaluation=evaluation))
        for part, path in paths.items()
    }
    excluded = {r["session"] for group in groups.values() for r in group if r["inner"] == "test"}
    table = {}
    for role, part in (("fit", "train"), ("seen", "train"), ("unseen", "test")):
        history = [
            r for r in groups[part] if r["inner"] == "train" and r["session"] not in excluded
        ]
        by_user = defaultdict(list)
        for r in history:
            by_user[r["person"]].append(r)
        targets, labels, used = [], [], set()
        for row in groups[part]:
            if role == "fit":
                if row["inner"] != "val" or row["session"] in excluded:
                    continue
                labels.append({"key": row["key"], "chosen": row["chosen"]})
            elif row["inner"] != "test":
                continue
            refs = [h["key"] for h in by_user[row["person"]] if h["session"] != row["session"]]
            used.update(refs)
            target = {k: row[k] for k in ("key", "context", "responses", "source_index", "session")}
            targets.append(dict(person=row["person"], target=target, history=refs))
        table[role + "_targets"] = targets
        table[role + "_histories"] = [r for r in history if r["key"] in used]
        if role == "fit":
            table["fit_labels"] = labels
    return table


def energy(root):
    """Take the prepared text-only household view and the first seven days of choices."""
    if (root / "data/EnergyBridge-Pref").is_dir():
        root = root / "data/EnergyBridge-Pref"
    parquet = root / "history_choices.parquet"
    legacy = root / "history_choices.json"
    require(parquet.is_file() != legacy.is_file(), "Supply exactly one history choice table")
    if parquet.is_file():
        entries = pq.read_table(
            parquet, columns=["conversation_id", "chosen"], use_threads=False
        ).to_pylist()
        allowed = {r["conversation_id"]: r["chosen"] for r in entries}
        require(len(entries) == len(allowed), "Duplicate historical household choice")
    else:
        allowed = json.loads(legacy.read_text())
    require(
        len(allowed) == 1400 and all(type(v) is int and v in (0, 1) for v in allowed.values()),
        "Expected 1,400 binary historical household choices",
    )
    observed = set()
    table = defaultdict(list)
    for side, count in (("seen", 120), ("unseen", 80)):

        def read(name):
            return pq.read_table(root / side / (name + ".parquet")).to_pylist()

        history = read("history_text")
        queries = read("test")
        links = read("history_map")
        require(
            (len(history), len(queries), len(links)) == (7 * count, 3 * count, 3 * count),
            "Unexpected household count",
        )
        for i in range(count):
            days = history[i * 7 : i * 7 + 7] + queries[i * 3 : i * 3 + 3]
            keys = [r["conversation_id"] for r in days]
            person = digest("EnergyBridge-Personalized|14bd|" + ",".join(keys[:7]))
            rows = []
            for day, item in enumerate(days, 1):
                key = keys[day - 1]
                require(
                    item["user_id"] == person and len(item["context"]) == 1, "Household mismatch"
                )
                responses = [item[k]["content"] for k in ("response_a", "response_b")]
                r = dict(
                    key=key,
                    context=item["context"][0]["content"],
                    responses=responses,
                    person=person,
                    session=key,
                    ordinal=day,
                    candidate_ids=[digest(key + t) for t in responses],
                )
                if day <= 7:
                    r["chosen"] = allowed[key]
                    observed.add(key)
                else:
                    link = links[3 * i + day - 8]
                    require(
                        key not in allowed
                        and link == dict(conversation_id=key, history_ids=keys[:7]),
                        "Invalid history link",
                    )
                rows.append(r)
            for role in ("fit", "seen") if side == "seen" else ("unseen",):
                stop = 4 if role == "fit" else 7
                table[role + "_histories"].extend(rows[:stop])
                for r in rows[stop : stop + 3]:
                    target = r.copy()
                    if role == "fit":
                        table["fit_labels"].append(
                            dict(key=target["key"], chosen=target.pop("chosen"))
                        )
                    table[role + "_targets"].append(
                        dict(target=target, person=person, history=keys[:stop])
                    )
    require(set(allowed) == observed, "History file contains unknown choices")
    return table


def export(inputs, kind, dest):
    expected = {name for name in PINS["files"] if name.startswith(kind + "_")}
    files = {}
    for field, rows in inputs.items():
        name = f"{kind}_{field}.jsonl"
        require(name in expected, "Unrecognized split")
        payload = "".join(
            json.dumps(r, ensure_ascii=False, sort_keys=kind == "energy", separators=(",", ":"))
            + "\n"
            for r in rows
        ).encode()
        require(
            sha256(payload).hexdigest() == PINS["files"][name],
            f"Split differs from the registered file: {name}",
        )
        path = dest / ("fit" if field.startswith("fit_") else "evaluation") / "prb" / name
        require(not path.exists(), f"Already exists: {path}")
        files[path] = payload
    require({p.name for p in files} == expected, "Missing dataset fields")
    for path, payload in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(payload)
    print(f"Verified and wrote {len(files)} files for {kind}")


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for source checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=KINDS)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    kind = args.dataset
    if kind == "energy":
        table = energy(args.source)
    else:
        paths = {}
        for part, expected in SOURCES[kind]["parquet"].items():
            path = args.source / (part + ".parquet")
            with path.open("rb") as f:
                require(
                    file_digest(f, "sha256").hexdigest() == expected,
                    f"Source file mismatch: {path}",
                )
            paths[part] = path
        table = reddit(paths) if kind == "reddit" else personal_reward_bench(paths, kind)
    export(table, kind, args.output)


if __name__ == "__main__":
    main()

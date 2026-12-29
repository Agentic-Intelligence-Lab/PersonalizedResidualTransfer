"""Turn one file of paired preference episodes into strictly separated PRT inputs."""

import argparse
import json
import tempfile
from pathlib import Path

from . import data
from .data import require

MENU = {"key", "source", "context", "responses"}


def ident(value):
    return isinstance(value, str) and value.strip() == value and bool(value)


def convert(path, output):
    require(not output.exists(), "Choose a new output directory")
    pieces = {k: ([], {}, []) for k in data.ROLES}
    labels, by_menu, origins, histories, questions = {}, {}, {}, {}, set()

    def menu(row, person, labeled):
        ctx, a, b = data.title(row)
        key, source = row["key"], row["source"]
        require(ident(key) and ident(source), "Invalid key or source")
        prompt = " ".join(ctx.split())
        require(
            prompt and origins.setdefault(prompt, source) == source,
            "Use one global source for identical normalized prompts",
        )
        require(a.strip() != b.strip(), "Two identical responses")
        out = dict(person=person, key=key, session=source, context=ctx, responses=[a, b])
        if labeled:
            y = row["chosen"]
            require(type(y) is int and y in (0, 1), "chosen must be integer 0 or 1")
            require(labels.setdefault(key, y) == y, "Conflicting label for an event")
            out["chosen"] = y
        # Catch a re-keyed or swapped copy of the very same user's target.
        sig = (person, prompt, tuple(sorted((" ".join(a.split()), " ".join(b.split())))))
        require(by_menu.setdefault(sig, key) == key, "Duplicate or reversed menu under another key")
        return out

    for number, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        try:
            x = json.loads(line)
            require(
                isinstance(x, dict) and x.get("split") in pieces, "Expected fit, seen or unseen"
            )
            split = x["split"]
            train = split == "fit"
            fields = MENU | {"split", "person", "history"} | ({"chosen"} if train else set())
            require(set(x) == fields, "Invalid target columns. Only fit targets can have chosen.")
            person = x["person"]
            require(ident(person) and isinstance(x["history"], list), "Invalid person or history")
            tgt = menu(x, person, train)
            key = tgt["key"]
            require(key not in questions, "Duplicate target")
            questions.add(key)
            targets, cache, truth = pieces[split]
            if train:
                truth.append(dict(key=key, chosen=tgt.pop("chosen")))
            refs = []
            for h in x["history"]:
                require(
                    isinstance(h, dict) and set(h) == (MENU | {"chosen"}), "Invalid history columns"
                )
                item = menu(h, person, True)
                i = item["key"]
                require(
                    i not in refs and item["session"] != tgt["session"],
                    "Repeated history or target-source overlap",
                )
                require(
                    histories.setdefault(i, item) == item, "Inconsistent history or different owner"
                )
                cache[i] = item
                refs.append(i)
            targets.append(dict(person=person, target=tgt, history=refs))
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Row {number}: {exc}") from exc
    require(questions.isdisjoint(histories), "Target appears in a history")
    panels = {}
    for packet in pieces["fit"][0]:
        # The fitting code creates one set of held-source tasks per history panel.
        panel = tuple(sorted(packet["history"]))
        for key in panel:
            pair = (packet["person"], key)
            require(
                panels.setdefault(pair, panel) == panel,
                "Use one fixed history panel per training person, or disjoint panels",
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        root = Path(directory) / "inputs"
        for role, (targets, history, truth) in pieces.items():
            part = "fit" if role == "fit" else "evaluation"
            folder = root / part / "prb"
            folder.mkdir(parents=True, exist_ok=True)
            for field, rows in (
                ("histories", history.values()),
                ("targets", targets),
                ("labels", truth),
            ):
                if field == "labels" and role != "fit":
                    continue
                (folder / f"custom_{role}_{field}.jsonl").write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
                )
        raw, _ = data.load(root, "custom", prediction=True, registered=False)
        summary = {
            role: dict(
                owners=len({r[0][0] for r in rows}),
                targets=len(rows),
                histories=len(pieces[role][1]),
            )
            for role, rows in raw.items()
        }
        root.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.episodes, args.output), indent=2))


if __name__ == "__main__":
    main()

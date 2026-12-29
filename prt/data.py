"""History labels are known. Only training targets may carry a choice."""

import json
from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import torch

KINDS = ("arena", "reddit", "prism", "energy")

ROLES = ("fit", "seen", "unseen")

COUNTS = dict(
    arena=(56, 103, 284), reddit=(400, 1000, 1000), prism=(1216, 2177, 3033), energy=(360, 360, 240)
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(x):
    return sha256(json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def title(row):
    ctx, options = row["context"], row["responses"]
    require(
        isinstance(ctx, str)
        and isinstance(options, list)
        and len(options) == 2
        and all(isinstance(x, str) and x.strip() for x in options),
        "Invalid original menu",
    )
    return ctx, options[0], options[1]


def source(kind, row):
    key = "post_id" if kind == "reddit" else "session"
    require(isinstance(row[key], str) and row[key], "Missing independent source key")
    return row[key]


def history_key(reference):
    if isinstance(reference, str):
        return reference
    require(
        isinstance(reference, dict) and isinstance(reference.get("key"), str),
        "Unknown original history reference",
    )
    return reference["key"]


PINS = json.loads(Path(__file__).with_name("inputs.json").read_text())


def read(root, kind, role, data, registered):
    if data == "labels" and role != "fit":
        raise ValueError("Evaluation labels are not a model input")
    part = "fit" if role == "fit" else "evaluation"
    path = root / part / "prb" / f"{kind}_{role}_{data}.jsonl"
    require(path.is_file() and not path.is_symlink(), f"Missing input {path}")
    raw = path.read_bytes()
    if registered:
        require(
            sha256(raw).hexdigest() == PINS["files"][path.name],
            f"Input differs from the paper split: {path.name}",
        )
    return [json.loads(line) for line in raw.splitlines()]


def load(root, kind, *, prediction=False, registered=True):
    require(kind in KINDS or (kind == "custom" and not registered), "Unknown dataset")
    roles_to_read = ROLES if prediction else ("fit",)
    roles, menus = {}, {}
    all_targets = set()
    known = set()
    blind = set()
    for role in roles_to_read:
        n = COUNTS[kind][ROLES.index(role)] if registered else None
        history = read(root, kind, role, "histories", registered)
        targets = read(root, kind, role, "targets", registered)
        cache = {r["key"]: r for r in history}
        require(
            len(cache) == len(history)
            and (targets or (not registered and role != "fit"))
            and (n is None or len(targets) == n),
            "Original role count changed",
        )
        labels_by_key = {}
        if role == "fit":
            rows = read(root, kind, role, "labels", registered)
            labels_by_key = {row["key"]: row["chosen"] for row in rows}
            require(
                len(labels_by_key) == len(rows) == len(targets)
                and all(type(y) is int and y in (0, 1) for y in labels_by_key.values()),
                "Invalid fitting label roster",
            )
        if role != "fit":
            blind.update(row["target"]["key"] for row in targets)
        known.update(cache)
        known.update(labels_by_key)
        packets = []
        for x in targets:
            target = x["target"]
            key = target["key"]
            require("chosen" not in target and key not in all_targets, "Invalid blind target")
            all_targets.add(key)
            owner = x["person"]
            require(target.get("person", owner) == owner, "Target owner changed")
            refs = tuple(map(history_key, x["history"]))
            require(
                len(refs) == len(set(refs))
                and key not in refs
                and (not labels_by_key or key in labels_by_key),
                "Invalid registered history or fit label match",
            )
            eligible = tuple(cache[ref] for ref in refs)
            require(
                all(
                    h["person"] == owner
                    and type(h["chosen"]) is int
                    and h["chosen"] in (0, 1)
                    and source(kind, h) != source(kind, target)
                    for h in eligible
                ),
                "Registered target reads another owner or its own source",
            )
            if kind == "energy":
                expected = tuple(range(1, 5 if role == "fit" else 8))
                require(
                    tuple(sorted(h["ordinal"] for h in eligible)) == expected
                    and target["ordinal"] > max(expected),
                    "Electricity history must precede target",
                )
            physical = title(target)
            history_pairs = tuple(title(h) for h in eligible)
            want = (owner, key, source(kind, target), physical)
            packets.append(
                (
                    want,
                    tuple(
                        (h["key"], source(kind, h), p, 1 - h["chosen"], h.get("ordinal", 0))
                        for h, p in zip(eligible, history_pairs, strict=True)
                    ),
                    1 - labels_by_key[key] if labels_by_key else None,
                )
            )
            for pair in (*history_pairs, physical):
                menus.setdefault(pair, len(menus))
        roles[role] = packets
    require(known.isdisjoint(blind), "Evaluation target appears in the fit set or a history")
    if registered and prediction:
        require(digest(list(menus)) == PINS["pair"][kind]["order"], "Comparison order changed")
    if prediction:
        owners = {k: {x[0][0] for x in values} for k, values in roles.items()}
        require(roles["seen"] or roles["unseen"], "No prediction targets")
        if kind == "custom":
            require(owners["seen"] <= owners["fit"], "Seen owner missing from training")
        require(not owners["unseen"] & owners["fit"], "Unseen user appeared in training")
    return roles, menus


@dataclass
class Case:
    person: str
    key: str
    held: str
    h: tuple
    q: int
    target: object
    weight: float
    aux: bool


def connected(data, basis):
    """Transitive closure of normalized request/source aliases for the public sets."""
    parent = {}

    def root(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    if basis.kind != "energy":
        for rows in data.values():
            for row in rows:
                for x in (*row.history, *row.queries):
                    parent[root(x[1])] = root(basis.origins[x[2]])
    return {x: root(x) for x in parent if isinstance(x, str)}


def episodes_for(rows, kind, training, aliases):
    """Apply the held-source closure before packing or shuffling."""

    def get(s):
        return aliases.get(s, s)

    out = []
    for row in rows:
        groups = defaultdict(list)
        for h in row.history:
            groups[get(h[1])].append(h)
        n = len({get(q[1]) for q in row.queries})
        sizes = defaultdict(int)
        for q in row.queries:
            sizes[get(q[1])] += 1
        for key, source, q, y in row.queries:
            require((y is not None) == training, "Wrong role labels")
            history = tuple(h for h in row.history if get(h[1]) != get(source))
            out.append(
                Case(
                    row.person,
                    key,
                    source,
                    history,
                    q,
                    y,
                    1.0 / (len(rows) * n * sizes[get(source)]),
                    False,
                )
            )
        if training:
            for g, targets in groups.items():
                first = min(x[4] for x in targets)
                support = tuple(
                    h for h in row.history if get(h[1]) != g and (kind != "energy" or h[4] < first)
                )
                if support:
                    for key, source, q, y, _ in targets:
                        out.append(
                            Case(
                                row.person,
                                key,
                                source,
                                support,
                                q,
                                y,
                                0.5 / (len(rows) * len(groups) * len(targets)),
                                True,
                            )
                        )
    return out


def audit_flip(rows, cases, kind, aliases):
    def related(s):
        return aliases.get(s, s)

    built = {}
    for row in rows:
        for group in {related(item[1]) for item in (*row.history, *row.queries)}:

            def flipped(item):
                return (*item[:3], 1 - item[3], *item[4:]) if related(item[1]) == group else item

            other = replace(
                row,
                history=tuple(map(flipped, row.history)),
                queries=tuple(map(flipped, row.queries)),
            )
            for x in episodes_for([other], kind, True, aliases):
                if related(x.held) == group:
                    require(x.key not in built, "Duplicate audit trial")
                    built[x.key] = x
    require(len(built) == len(cases), "Missing isolated trial")
    for case in cases:
        x = built[case.key]
        require(
            x.target != case.target
            and replace(x, target=None, weight=case.weight) == replace(case, target=None),
            "Held labels reaching input",
        )
        require(
            all(related(h[1]) != related(case.held) for h in case.h), "Held source reaches input"
        )
    return len(built)


def canonical_people(rows, aliases):
    def tagged(item):
        group = aliases.get(item[1], item[1])
        return (item[0], "joined:" + group.hex() if isinstance(group, bytes) else group, *item[2:])

    return [
        replace(
            row, history=tuple(map(tagged, row.history)), queries=tuple(map(tagged, row.queries))
        )
        for row in rows
    ]


def batches(rows):
    groups = defaultdict(list)
    for x in rows:
        groups[max(1, len(x.h) - 1).bit_length()].append(x)
    for n, group in sorted(groups.items()):
        for j in range(0, len(group), 96):
            yield group[j : j + 96]


def parts(items, n):
    for g in batches(items):
        for i in range(0, len(g), n):
            yield g[i : i + n]


def joined_case_slots(rows, aliases, h):
    indices = torch.zeros((len(rows), h + 1), dtype=torch.long)
    source = torch.full((len(rows), h), -1, dtype=torch.long)
    day = torch.zeros_like(source)
    for i, row in enumerate(rows):
        joined = [aliases.get(x[1], x[1]) for x in row.h]
        if aliases.get(row.held, row.held) in joined:
            raise ValueError("Target joined source reaches a donor tensor")
        groups = {key: j for j, key in enumerate(dict.fromkeys(joined))}
        source[i, : len(joined)] = torch.tensor([groups[key] for key in joined], dtype=torch.long)
        indices[i, : len(joined)] = torch.tensor([item[2] for item in row.h], dtype=torch.long)
        indices[i, -1] = row.q
        day[i, : len(joined)] = torch.tensor([item[4] for item in row.h], dtype=torch.long)
    return indices, source, day

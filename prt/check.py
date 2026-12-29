"""Validate the prepared roster and cohort boundaries without loading any weights."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from . import data, evidence, model, population, scopes


class Sources:
    train_rows = population.Basis.train_rows

    def __init__(self, kind, menus):
        self.kind = kind
        self.origins = [sha256(" ".join(q.split()).encode()).digest() for q, _, _ in menus]


def inspect(root, kind, custom=False):
    data.require(__debug__, "Enable Python assertions for the checks")
    raw, menus = data.load(root, kind, prediction=True, registered=not (custom or kind == "custom"))
    basis = Sources(kind, menus)
    grouped = {k: population.episodes(v, menus, kind) for k, v in raw.items()}
    linked = data.connected(grouped, basis)
    rows = {k: data.canonical_people(v, linked) for k, v in grouped.items()}
    mapping, outer = model.outer(basis, rows["fit"])
    data.require(len(mapping) >= 4, "Insufficient number of independent users for four folds")
    coverage = {}
    for role, records in rows.items():
        cases = data.episodes_for(records, kind, role == "fit", {})
        if role == "fit":
            data.audit_flip(records, cases, kind, {})
        counts = [len({v[1] for v in c.h}) for c in cases if not c.aux]
        coverage[role] = dict(
            owners=len({r.person for r in records}),
            queries=len(counts),
            zero=sum(n == 0 for n in counts),
            one=sum(n == 1 for n in counts),
            multiple=sum(n >= 2 for n in counts),
        )
    planned = []
    for _, held, keep in scopes.plan(basis, rows, {"mapping": mapping}):
        sizes = []
        for _, inside, _ in evidence.blocks(basis, keep, mapping):
            for _, nested, _ in evidence.blocks(basis, inside, mapping):
                users = len({r.person for r in nested})
                data.require(users > 2, "Too few users in a nested reference fit")
                sizes.append(users)
            data.require(
                any(r.history for r in inside), "No usable support in a nested teacher fit"
            )
        data.require(sizes, "Not enough independent folds to fit contextual transfer")
        planned.append(
            dict(
                held_users=len({r.person for r in held}),
                fit_users=len({r.person for r in keep}),
                smallest_nested_fit=min(sizes),
            )
        )
    return dict(
        dataset=kind, menus=len(menus), splits=coverage, outer_folds=len(outer), cohorts=planned
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=(*data.KINDS, "custom"), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--custom", action="store_true")
    args = p.parse_args()
    print(json.dumps(inspect(args.data, args.dataset, args.custom), indent=2))


if __name__ == "__main__":
    main()

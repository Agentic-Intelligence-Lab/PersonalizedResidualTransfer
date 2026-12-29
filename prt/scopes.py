"""Training and application of the source-verified, two-view C extension."""

import gc
from collections import defaultdict
from dataclasses import replace

import torch

from . import context, data, evidence, exposure, joint, model, population, teacher
from .bank import Bank, encode
from .data import require
from .model import SEEDS, person_key


def signature(rows):
    return data.digest(
        [(r.person, [x[0] for x in r.history], [x[0] for x in r.queries]) for r in rows]
    )


def reference(basis, rows):
    if basis.blocks != "A":
        return model.train_b(basis, rows, "A" in basis.blocks)
    fold, _, meta = population.crossfit(basis, rows)
    population.audit_provenance(rows, fold, basis, meta)
    p = meta["final"]
    return p["params"]["A"], p["alpha"][0]


def context_state(basis, roles, state):
    if basis.blocks != "A":
        return state
    base = state["base"]
    mapping, folds = model.outer(basis, roles["fit"])
    return dict(
        final=base["a"],
        head=base["c"],
        scale=base["scale"],
        mapping=mapping,
        refs={k: reference(basis, rows) for k, rows in folds.items()},
    )


def plan(basis, roles, state):
    mapping, folds = model.outer(basis, roles["fit"])
    require(mapping == state["mapping"], "Fit roster no longer matches")
    by_key = {**folds, "final": roles["fit"]}
    by_person = defaultdict(list)
    for role in ("seen", "unseen"):
        for row in roles.get(role, ()):
            by_person[row.person].append(row)
    if not by_person:
        return [(k, [], v) for k, v in by_key.items()]
    groups = defaultdict(list)
    unknown = {}
    scopes = {k: model.direction_model.scope(v, basis) for k, v in by_key.items()}
    for person, rows in by_person.items():
        tags = set().union(
            *(model.direction_model.tags((*r.history, *r.queries), basis) for r in rows)
        )
        preferred = mapping.get(person_key(person), "final")
        for k in dict.fromkeys((preferred, "final", *folds)):
            if model.direction_model.independent(person, tags, scopes[k]):
                groups[k].extend(rows)
                break
        else:
            unknown[person_key(person)] = rows

    def allocate(table):
        if not table:
            return
        held = [r for rows in table.values() for r in rows]
        try:
            allowed = basis.train_rows(roles["fit"], held)
        except ValueError:
            if len(table) == 1:
                raise
            allowed = []
        if len({r.person for r in allowed}) < 8 and len(table) > 1:
            names = sorted(table)
            for piece in (names[: len(names) // 2], names[len(names) // 2 :]):
                allocate({k: table[k] for k in piece})
        else:
            k = "extra" + str(len(by_key))
            groups[k] = held
            by_key[k] = allowed

    allocate(unknown)
    result = []
    for k, keep in by_key.items():
        if groups[k]:
            evidence.check_disjoint(basis, keep, groups[k])
            result.append((k, groups[k], keep))
    return result


def column(pair, index, device):
    return tuple(torch.as_tensor(t, device=device) for t in (pair[0][index], pair[1]))


def make_bank(native, tokenizer, menus, roles, basis, offload=False):
    cases = evidence.examples(roles["fit"], basis.kind)
    encoded = encode(native, tokenizer, menus)
    bank = Bank(native, encoded, cases, offload=offload)
    context.prepare(bank)
    return bank


def fit(bank, basis, roles, reader, original):
    state = context_state(basis, roles, original)
    outer, folds = model.outer(basis, roles["fit"])
    roster = {**folds, "final": roles["fit"]}
    cached = {
        signature(roster[k]): ref for k, ref in {**state["refs"], "final": state["final"]}.items()
    }
    teachers = {}
    fitted = {}

    def refit(rows):
        key = signature(rows)
        if key not in cached:
            cached[key] = reference(basis, rows)
        return cached[key]

    def warm(rows):
        key = signature(rows)
        if key not in teachers:
            fit_data = teacher.training(bank, basis, reader, rows, outer, refit)
            teachers[key] = (
                [teacher.train(bank, fit_data, seed) for seed in SEEDS],
                evidence.fit_head(basis, reader, rows, outer, refit),
            )
        return teachers[key]

    audited = False
    for name, people, keep in plan(basis, roles, state):
        print(f"Context scope {name}, {len(keep)} fit groups", flush=True)
        key = signature(keep)
        if key in fitted:
            continue
        packs = {s: [] for s in SEEDS}
        train = evidence.examples(keep, basis.kind)
        for fold, inside, held in evidence.blocks(basis, keep, outer):
            sub = [c for c in train if outer[person_key(c.person)] == fold]
            if not sub:
                continue
            evidence.check_disjoint(basis, inside, list(held) + list(people))
            require({c.person for c in sub} == {r.person for r in held}, "Missing fit owner")
            weights, head = warm(inside)
            matrix, _ = evidence.material(sub, basis, reader, refit(inside))
            if not audited:
                focus = sub[:16]
                original = evidence.material(focus, basis, reader, refit(inside))
                flipped = evidence.material(
                    [replace(c, target=1 - c.target) for c in focus], basis, reader, refit(inside)
                )
                require(original == flipped, "Prediction evidence depends on its held-out target")
                audited = True
            bundle = evidence.tensors(matrix, basis)
            for j, seed in enumerate(SEEDS):
                h = column(head, j, bank.device)
                pack = joint.prepare(bank, bundle, (h, h), seed, weights[j], None, audit=(j == 0))
                packs[seed].append(pack)
            # No target label enters the evidence, query, donor selection or teacher.
            y = torch.tensor([c.target for c in sub], device=bank.device, dtype=torch.float)
            for seed in SEEDS:
                packs[seed][-1].y = y
        require(sum(len(b.y) for b in packs[SEEDS[0]]) == len(train), "Incomplete fit")
        updates = [joint.train(bank, packs[s], s) for s in SEEDS]
        del packs
        weights, head = warm(keep)
        fitted[key] = dict(reference=refit(keep), teachers=weights, head=head, updates=updates)
        gc.collect()
    return dict(
        mapping=outer, head=state["head"], scale=state["scale"], final=state["final"], scopes=fitted
    )


@torch.no_grad()
def predict(bank, basis, roles, keys, reader, trained):
    jobs = plan(basis, roles, trained)
    states = {"final": trained["final"]}
    mapping = {}
    for k, people, keep in jobs:
        key = signature(keep)
        require(
            key in trained["scopes"],
            "No safe model for this query cohort. Train again with --plan-queries.",
        )
        states[k] = trained["scopes"][key]["reference"]
        for r in people:
            mapping[person_key(r.person)] = k
    exposure_keys = exposure.inventory(roles["fit"])
    archive = {}
    for role in ("seen", "unseen"):
        group = data.episodes_for(roles[role], basis.kind, False, {})
        if not group:
            continue
        values = evidence.measures(group, basis, reader, None, (states, exposure_keys, mapping))
        archive.update({c.key: value for c, value in zip(group, values, strict=True)})
    records = {}
    for k, people, keep in jobs:
        scope = trained["scopes"][signature(keep)]
        external = data.episodes_for(people, basis.kind, False, {})
        matrix, _ = evidence.material(external, basis, reader, scope["reference"], deploy=archive)
        bundle = evidence.tensors(matrix, basis)
        results = []
        for j, seed in enumerate(SEEDS):
            heads = (
                column((trained["head"], trained["scale"]), j, bank.device),
                column(scope["head"], j, bank.device),
            )
            pack = joint.prepare(bank, bundle, heads, seed, scope["teachers"][j], None)
            layer = context.Update(bank.a).to(bank.device)
            layer.load_state_dict(scope["updates"][j]["state"])
            results.append(joint.predict(bank, layer.eval(), pack)["ours"].cpu())
        values = torch.stack(results, dim=1)
        require(bool(values.isfinite().all()), "Nonfinite contextual margins")
        records.update({c.key: v for c, v in zip(external, values, strict=True)})
    require(len(records) == sum(len(keys[r]) for r in ("seen", "unseen")), "Query coverage changed")
    return {
        r: torch.stack([records[key] for key in keys[r]]) for r in ("seen", "unseen") if keys[r]
    }

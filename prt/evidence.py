"""Build cross-fitted episodes and physically remove the whole source under test."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple

import torch

from . import data, direction, exposure, transfer
from . import model as f
from .model import SEEDS
from .native import fit_head as train_head


def examples(rows, kind):
    cases = data.episodes_for(rows, kind, True, {})
    data.audit_flip(rows, cases, kind, {})
    return cases


def blinded(cases):
    return [replace(c, target=None) for c in cases]


def materialize(basis, states):
    if basis.blocks == "A":
        return {k: f.blank_view(f.a_logits(basis, v))["final"] for k, v in states.items()}
    return f.materialize(basis, states)


def terms(group, basis, tables, mapping, contextual):
    if basis.blocks != "A":
        return f.packet(group, basis, tables, mapping, contextual)
    people = {c.person: mapping[f.person_key(c.person)] for c in group} if mapping else None
    e, ids, src, days = f.stable_packet(group, basis, tables, people)
    assert not e["stable"].count_nonzero()
    item = transfer.conditioned_stable(e, None, None, None)
    return item, ids, src, days, None, None, None


def omit(c, j):
    key, src, menu, _, _ = c.h[j]
    h = tuple(x for x in c.h if x[1] != src)
    return replace(c, key=key, held=src, h=h, q=menu, target=None, weight=1.0, aux=True)


def verify_drop(c, j):
    trial = omit(c, j)
    assert trial.held != c.held and all(v[1] not in {trial.held, c.held} for v in trial.h)
    other = replace(c, h=tuple((*h[:3], 1 - h[3], h[4]) if h[1] == trial.held else h for h in c.h))
    assert trial == omit(other, j)
    return trial


class Measure(NamedTuple):
    base: float
    static: list
    scale: list
    geom: tuple


@torch.no_grad()
def measures(cases, basis, reader, reference, deploy=None, mode="joint"):
    local = (
        materialize(basis, {"final": reference})
        if deploy is None
        else materialize(basis, deploy[0])
    )
    tables = local
    found = {}
    for group in data.parts(cases, 32):
        assert all(c.target is None and all(x[1] != c.held for x in c.h) for c in group)
        item, ids, src, days, axes, _, _ = terms(group, basis, tables, None, True)
        if deploy is not None and basis.blocks != "A":
            used = exposure.used_sources(group, src, deploy[1])
            gain = exposure.innovation(reader.context[ids], item["rho"], used)
            item = exposure.rebalance(item, reader.text[ids], gain)
            proof, ix, source, d, axes, _, _ = terms(group, basis, local, deploy[2], True)
            assert torch.equal(ids, ix) and torch.equal(source, src) and torch.equal(days, d)
            item["purged"] = proof
        fields = reader(item, ids, src, days, basis.kind == "energy", axes, mode=mode)
        assert all(torch.isfinite(v).all() for v in fields)
        rows = [t.cpu().tolist() for t in fields]
        for c, ix, vals in zip(group, ids.cpu().tolist(), zip(*rows), strict=True):
            assert [h[2] for h in c.h] == ix[: len(c.h)] and c.q == ix[-1]
            found[id(c)] = Measure(*vals[:3], vals[3:])
    return [found[id(c)] for c in cases]


def head(cases, observed):
    z = torch.tensor([m.base for m in observed])
    x = torch.tensor([m.static for m in observed])
    y = torch.tensor([c.target for c in cases], dtype=torch.float)
    w = torch.tensor([c.weight for c in cases], dtype=torch.float)
    scale = float(((w / w.sum()) @ x[:, 1].square()).sqrt().clamp_min(1e-4))
    x = f.normalize(x, scale)
    assert ((y == 0) | (y == 1)).all()
    return torch.stack([train_head(z, x, y, w, s)[1] for s in SEEDS]), scale


def check_disjoint(basis, inside, held):
    f.ensure_independent(inside, held, basis)
    assert exposure.inventory(inside).isdisjoint(exposure.inventory(held))
    assert set(r.person for r in inside).isdisjoint(r.person for r in held)


def blocks(basis, keep, outer):
    def fold(r):
        return outer[f.person_key(r.person)]

    for key in sorted(set(map(fold, keep))):
        held = [r for r in keep if fold(r) == key]
        inside = basis.train_rows(keep, held)
        check_disjoint(basis, inside, held)
        yield key, inside, held


def fit_head(basis, reader, rows, outer, refit):
    # The entire head, scale and upstream utilities are derived from this roster only.
    cases = examples(rows, basis.kind)
    lookup = {}
    for k, inside, held in blocks(basis, rows, outer):
        sub = [c for c in cases if outer[f.person_key(c.person)] == k]
        xx = measures(blinded(sub), basis, reader, refit(inside))
        lookup.update(zip(map(id, sub), xx, strict=True))
    return head(cases, [lookup[id(c)] for c in cases])


def packet(rows, device, within):
    # Fixed tensors only. No queried label in this structure.
    h = max(1, max(len(c.h) for c, _ in rows))
    G = max(1, max(len(set(x[1] for x in c.h)) for c, _ in rows))
    n = len(rows)
    a = torch.zeros(n, h, G)
    menus = torch.zeros(n, h, dtype=torch.long)
    K = torch.zeros(n, h, h)
    D, r, expose = [torch.zeros(n, h) for _ in range(3)]
    k = torch.zeros(n, h, 4)
    for i, (c, m) in enumerate(rows):
        assert c.target is None and all(x[1] != c.held for x in c.h)
        j = len(c.h)
        groups = {}
        for ix, x in enumerate(c.h):
            g = groups.setdefault(x[1], len(groups))
            a[i, ix, g] = 1
            menus[i, ix] = x[2]
        if j:
            gram, cv, rhs, old = m.geom
            K[i, :j, :j] = torch.tensor([q[:j] for q in gram[:j]])
            D[i, :j] = torch.tensor(cv[:j])
            r[i, :j] = torch.tensor(rhs[:j])
            k[i, :j] = torch.tensor(old[:j])
            expose[i, :j] = torch.tensor(m.scale[:j])
    return SimpleNamespace(
        **{
            x: v.to(device)
            for x, v in dict(
                within=torch.full((n,), within, dtype=torch.bool),
                K=K,
                D=D,
                r=r,
                k=k,
                gain=expose,
                assign=a,
                h=menus,
                q=torch.tensor([c.q for c, _ in rows]),
                base=torch.tensor([m.base for _, m in rows]),
                static=torch.tensor([m.static for _, m in rows]),
            ).items()
        }
    )


def material(cases, basis, reader, ref, deploy=None):
    blind = blinded(cases)
    target = (
        measures(blind, basis, reader, ref) if deploy is None else [deploy[c.key] for c in blind]
    )
    trials = {}
    links = []
    labels = {}
    checks = 0
    for c in blind:
        assert c.target is None
        assert not direction.tags(c.h, basis).intersection(
            {("s", c.held), ("p", basis.origins[c.q])}
        )
        groups = list(dict.fromkeys(x[1] for x in c.h))
        handles = []
        if len(groups) > 1:
            for j, x in enumerate(c.h):
                removed = verify_drop(c, j)
                if basis.kind == "energy":
                    first_day = min(v[4] for v in c.h if v[1] == x[1])
                    removed = replace(removed, h=tuple(v for v in removed.h if v[4] < first_day))
                    assert all(0 < v[4] < first_day for v in removed.h)
                    if not removed.h:
                        continue
                assert direction.tags((x,), basis).isdisjoint(direction.tags(removed.h, basis))
                assert removed.target is None and removed.q == x[2]
                keep = [v for v in groups if v != x[1] and any(z[1] == v for z in removed.h)]
                assert list(dict.fromkeys(t[1] for t in removed.h)) == keep
                assert (
                    tuple(
                        v
                        for v in c.h
                        if v[1] != x[1] and (basis.kind != "energy" or v[4] < first_day)
                    )
                    == removed.h
                )
                key = (removed.person, removed.held, removed.h, removed.q)
                trials.setdefault(key, removed)
                assert labels.setdefault(key, x[3]) == x[3]
                handles.append(
                    (key, [groups.index(v) for v in keep], 1.0 / sum(t[1] == x[1] for t in c.h))
                )
                checks += 1
        links.append(handles)
    # Trial labels stored separately, no access during evidence construction.
    proof = measures(list(trials.values()), basis, reader, ref) if trials else []
    results = {k: (trials[k], v, labels[k]) for k, v in zip(trials, proof, strict=True)}
    return [(c, m, link, results) for c, m, link in zip(blind, target, links, strict=True)], dict(
        drops=checks, unique=len(trials)
    )


def tensors(rows, basis):
    device = basis.device
    within = basis.blocks == "A"
    primary = packet([(c, m) for c, m, _, _ in rows], device, within)
    keys = {}
    dest = []
    src = []
    index = []
    mass = []
    trials = []
    for i, (c, m, links, results) in enumerate(rows):
        for key, groups, w in links:
            if key not in keys:
                keys[key] = len(keys)
                trials.append(results[key])
            for j, g in enumerate(groups):
                dest.append(i * primary.assign.size(-1) + g)
                src.append(keys[key])
                index.append(j)
                mass.append(w)
    cnt = Counter((c.person, c.held) for c, *_ in rows)
    ppl = Counter(k for k, _ in cnt)
    w = [1.0 / (cnt[c.person, c.held] * ppl[c.person] * len(ppl)) for c, *_ in rows]
    proof = None
    if trials:
        q = packet([(c, m) for c, m, y in trials], device, within)

        def to(a):
            return torch.tensor(a, device=device)

        dst = to(dest)
        order = dst.argsort(stable=True)
        ix, sizes = dst[order].unique_consecutive(return_counts=True)
        proof = SimpleNamespace(
            t=q,
            src=to(src),
            g=to(index),
            dest=ix,
            sizes=sizes,
            order=order,
            mass=to(mass),
            label=to([float(y) for _, _, y in trials]),
        )
    return SimpleNamespace(
        t=primary, proof=proof, weight=torch.tensor(w, device=device), persons=len(ppl)
    )

"""Fit reference utilities and read contextual evidence with held sources removed."""

from dataclasses import replace
from hashlib import sha256

import torch
from torch.nn import functional as F

from prt import direction as direction_model
from prt import exposure, fusion, residual, transfer, utility
from prt.data import audit_flip, episodes_for, joined_case_slots, parts, require
from prt.native import fit_head
from prt.population import audit_provenance, crossfit, final_view, flatten, population_a, ridge

SEEDS = (17, 29, 43)


def stable_packet(rows, basis, views, fold):
    h = max(1, max(len(row.h) for row in rows))
    ids, source, days = joined_case_slots(rows, {}, h)
    valid = source >= 0
    assign = F.one_hot(source.clamp_min(0), num_classes=int(source.max().clamp_min(0)) + 1)
    assign = assign.float() * valid.unsqueeze(-1)
    rho = (assign / assign.sum(1, keepdim=True).clamp_min(1.0)).sum(-1)
    values = [views[fold[row.person] if fold is not None else "final"] for row in rows]
    mask = F.pad(valid, (0, 1), value=True)
    prior = torch.stack([view[0][i] for view, i in zip(values, ids, strict=True)]) * mask
    feat = torch.stack([view[1][0][i] for view, i in zip(values, ids, strict=True)])
    feat = feat * mask.unsqueeze(-1)
    theta = torch.stack([view[2][0] for view in values])
    stable = theta[:, None, None] * (feat @ feat.transpose(-1, -2))
    votes = torch.zeros_like(rho)
    for i, item in enumerate(rows):
        votes[i, : len(item.h)] = torch.tensor([h[3] for h in item.h])
    packet = dict(b=prior, stable=stable, rho=rho, y=votes, assign=assign)
    return (
        {k: v.to(basis.device) for k, v in packet.items()},
        ids.to(basis.device),
        source.to(basis.device),
        days.to(basis.device),
    )


def person_key(person):
    # The fold salt is part of the original split specification.
    return sha256(("621:" + person).encode()).hexdigest()


def fit_a(basis, roster, enabled):
    if not enabled:
        return None
    ids, y, mass = flatten(roster)
    x = basis.pair[ids]
    groups = (x[:, :1], x[:, 1:2], x[:, 2:])
    scale = torch.cat(
        [
            (mass[:, None] * g.square()).sum().sqrt().clamp_min(1e-7).repeat(g.size(1))
            for g in groups
        ]
    )
    fit = ridge(x / scale, y, mass) / scale
    raw = (x @ fit).clamp(-10, 10)
    alpha = ridge(raw[:, None], y, mass)[0].clamp_min(0)
    return fit, alpha


def a_logits(basis, state):
    if state is None:
        return torch.zeros(basis.n)
    weight, scale = state
    return ((basis.pair @ weight).clamp(-10, 10) * scale).clamp(-10, 10).float()


def blank_view(a):
    return {"final": (a, [torch.zeros_like(a[:, None])], a.new_zeros(1))}


def normalize(features, scale):
    copy = features.clone()
    copy[:, 1] = (copy[:, 1] / scale).clamp(-4, 4) * 0.025
    return copy


def ensure_independent(rows, excluded, basis):
    scope = direction_model.scope(rows, basis)
    for r in excluded:
        assert direction_model.independent(
            r.person, direction_model.tags((*r.history, *r.queries), basis), scope
        )


def train_b(basis, rows, with_a):
    """Input is already purged of the whole receiving cohort for C training."""
    assert basis.stable_only and basis.blocks == ("AB" if with_a else "B")
    fold, views, meta = crossfit(basis, rows)
    audit_provenance(rows, fold, basis, meta)
    assert all(set(s["params"]) == set(basis.blocks) for s in meta.values())
    references = {}
    for f in range(4):
        test = [r for r in rows if fold[r.person] == f]
        fit = basis.train_rows(rows, test)
        ensure_independent(fit, test, basis)
        references[f] = (
            a_logits(basis, fit_a(basis, fit, with_a)),
            direction_model.read(basis, direction_model.fit(basis, fit)),
        )
    public = population_a(basis, meta)
    cases = episodes_for(rows, basis.kind, True, {})
    contrast_packets = []
    packets = []
    with torch.no_grad():
        for group in parts(cases, 96):
            e, ids, src, _ = stable_packet(group, basis, views, fold)
            valid = F.pad(src >= 0, (0, 1), value=True)
            keys = [fold[r.person] for r in group]
            host = ids.cpu()

            def take(table):
                return (
                    torch.stack([table[k][ix] for k, ix in zip(keys, host, strict=True)]).to(e["b"])
                    * valid
                )

            y = e["b"].new_tensor([r.target for r in group])
            w = e["b"].new_tensor([r.weight for r in group])
            if with_a:
                contrast_packets.append((e, take(public), None, y, w))
            ua = take({k: r[0] for k, r in references.items()})
            ud = take({k: r[1] for k, r in references.items()})
            gram = residual.kernels(
                basis.text[host].to(basis.device), basis.attrs[host].float().to(basis.device), valid
            )
            # No contextual feature enters the utility fit.
            data = (ua[:, -1:], gram, ua[:, :-1, None].sigmoid(), e["y"], e["rho"], e["assign"], ud)
            packets.append((data, y, w))
    with torch.enable_grad():
        conflict = transfer.fit_conflict(contrast_packets) if with_a else 1.0
        theta = utility.fit(packets)
    assert (
        0 <= conflict <= 1
        and torch.isfinite(theta).all()
        and (theta[:8] >= 0).all()
        and theta.abs().max() <= 2
    )
    return dict(
        pop=meta["final"],
        conflict=conflict,
        theta=theta,
        ua=fit_a(basis, rows, with_a),
        ud=direction_model.fit(basis, rows),
    )


def materialize(basis, states):
    views, public, centers, directions, axes = {}, {}, {}, {}, {}
    for f, s in states.items():
        views[f] = final_view(basis, s["pop"])["final"]
        public[f] = population_a(basis, {f: s["pop"]})[f]
        centers[f] = a_logits(basis, s["ua"])
        directions[f] = direction_model.read(basis, s["ud"])
        axes[f] = transfer.stable_attr_axes(s["pop"], s["pop"], basis.attrs.size(1))
    return states, views, public, centers, directions, axes


def packet(group, basis, tables, mapping, contextual):
    states, views, public, center, direction, axes = tables
    keys = [mapping[person_key(c.person)] if mapping is not None else "final" for c in group]
    by_person = {c.person: f for c, f in zip(group, keys, strict=True)}
    e, ids, src, days = stable_packet(group, basis, views, by_person)
    valid = F.pad(src >= 0, (0, 1), value=True)
    host = ids.cpu()

    def get(table):
        return (
            torch.stack([table[f][ix] for f, ix in zip(keys, host, strict=True)]).to(e["b"]) * valid
        )

    a, d, p = get(center), get(direction), get(public)
    t = torch.stack([states[f]["theta"] for f in keys]).to(a)
    conflict = a.new_tensor([states[f]["conflict"] for f in keys])
    h = basis.text[host].to(basis.device)
    attrs = basis.attrs[host].float().to(basis.device)
    cooked, cold = fusion.build(e, p, conflict, a, d, t, h, attrs, src, contextual)
    if contextual:
        unconditioned, _ = fusion.build(e, p, conflict, a, d, t, h, attrs, src, False)
    else:
        unconditioned = cooked
    return (
        cooked,
        ids,
        src,
        days,
        torch.stack([axes[f] for f in keys]),
        cold[:, -1],
        fusion.plain(unconditioned),
    )


@torch.no_grad()
def measure(cases, basis, reader, tables, mapping, exposed, *, fitting=False):
    facts = []
    emitted = []
    layers = []
    live = changed = 0
    for group in parts(cases, 32):
        # Targets are removed before constructing either set of features.
        assert all(c.target is None and all(x[1] != c.held for x in c.h) for c in group)
        emitted.extend(group)
        item, ids, src, days, axes, cold, stable = packet(
            group, basis, tables, mapping if fitting else None, reader is not None
        )
        # The training reference excludes its receiver. Exposure attenuation applies only at deployment.
        if reader is not None and not fitting:
            used = exposure.used_sources(group, src, exposed)
            s = exposure.innovation(reader.context[ids], item["rho"], used)
            item = exposure.rebalance(item, reader.text[ids], s)
            facts.append(
                torch.stack(
                    (
                        used.sum(1).double(),
                        (src >= 0).sum(1).double(),
                        (used * s).double().sum(1),
                        (used & (s > 0)).sum(1).double(),
                    ),
                    -1,
                ).cpu()
            )
            if mapping is not None:
                proof, ix, source, dates, paxes, _, _ = packet(group, basis, tables, mapping, True)
                assert (
                    torch.equal(ix, ids) and torch.equal(src, source) and torch.equal(days, dates)
                )
                item["purged"] = proof
                # Projection used for the held examples must be purged as well.
                axes = paxes
        if reader is not None:
            z, x, ok, delta = reader(item, ids, src, days, basis.kind == "energy", axes)
            assert not bool(x[~ok].count_nonzero())
            live += int(ok.sum())
            changed += int((delta > 0).sum())
        else:
            z = stable
            x = z.new_zeros(len(group), 4)
        layers.append(torch.cat([cold[:, None], stable[:, None], z[:, None], x], -1).cpu())
    values = torch.cat(layers)[residual.restore_order(cases, emitted)]
    assert torch.isfinite(values).all()
    return (
        values,
        live,
        changed,
        torch.cat(facts)[residual.restore_order(cases, emitted)] if facts else None,
    )


def outer(basis, rows):
    people = sorted({r.person for r in rows}, key=person_key)
    mapping = {person_key(p): i % 4 for i, p in enumerate(people)}
    groups = {}
    for f in range(4):
        excluded = [r for r in rows if mapping[person_key(r.person)] == f]
        groups[f] = basis.train_rows(rows, excluded)
        ensure_independent(groups[f], excluded, basis)
    return mapping, groups


def fit_readout(stable, features, cases):
    choices = torch.tensor([case.target for case in cases], dtype=torch.float32)
    weights = torch.tensor([case.weight for case in cases], dtype=torch.float32)
    scale = float(((weights / weights.sum()) @ features[:, 1].square()).sqrt().clamp_min(1e-4))
    design = normalize(features, scale)
    heads = torch.stack([fit_head(stable, design, choices, weights, seed)[1] for seed in SEEDS])
    require(torch.isfinite(heads).all(), "Nonfinite readout")
    return heads, scale


def fit(basis, rows, reader, arm):
    require(arm == "ABC" and basis.blocks == "AB", "Wrong fit configuration")
    require(reader is not None, "Missing contextual reader")
    cases = episodes_for(rows, basis.kind, True, {})
    audit_flip(rows, cases, basis.kind, {})
    with_a = "A" in arm
    state = {"final": train_b(basis, rows, with_a)}
    mapping, folds = outer(basis, rows)
    refs = {}
    for f, keep in folds.items():
        print(f"Fitting reference fold {f + 1}/4 on {len(keep)} groups", flush=True)
        refs[f] = train_b(basis, keep, with_a)
    masked = [replace(case, target=None) for case in cases]
    values, _, _, _ = measure(
        masked, basis, reader, materialize(basis, refs), mapping, None, fitting=True
    )
    head, scale = fit_readout(values[:, 2], values[:, 3:], cases)
    state.update(mapping=mapping, refs=refs, head=head, scale=scale)
    return state

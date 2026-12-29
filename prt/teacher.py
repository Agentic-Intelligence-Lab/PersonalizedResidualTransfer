"""Training of the semantic Q/V warm start within one eligible cohort."""

import math
from collections import Counter, defaultdict
from dataclasses import replace
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from . import model as f
from .bank import Adapt
from .evidence import blinded, blocks, examples, measures


def agg(x, assign):
    return (x[..., None] * assign).sum(1)


def decision(base, t):
    return base + 0.5 * torch.tanh(2 * t)


def loss(z, y):
    return F.binary_cross_entropy_with_logits(z, y, reduction="none")


def forward(bank, data, idx, model, P, neutral):
    subset = data.edge[idx]
    e, rev = subset.unique(return_inverse=True)
    relation, vec = bank.read(e, model, P, neutral)
    r = relation[rev]
    term = (data.cf[idx] * r).sum(-1)
    single = agg(data.cs[idx] * r, data.assign[idx])
    return decision(data.base[idx], term), decision(data.single[idx], single), term, r, vec


def train(bank, data, seed):
    neutral = False
    torch.manual_seed(seed)
    P = bank.fit_basis(data.menus)
    model = Adapt(bank.a).to(bank.device)
    weights = dict(model.named_parameters())
    initial = {k: v.detach().clone() for k, v in weights.items()}
    opt = torch.optim.AdamW(
        [
            dict(params=[v for k, v in weights.items() if k != "W"], lr=0.0003),
            dict(params=[model.W], lr=0.003),
        ],
        weight_decay=0.01,
    )
    generator = torch.Generator().manual_seed(seed)
    norms = []
    for epoch in range(3):
        for ids in torch.randperm(data.n, generator=generator).split(64):
            idx = ids.to(bank.device)
            y = data.y[idx]
            mass = data.weight[idx] * data.n / len(idx)
            opt.zero_grad(set_to_none=True)
            full, single, t, r, vec = forward(bank, data, idx, model, P, neutral)
            live = data.live[idx]
            L = loss(full, y)
            S = (loss(single, y[:, None].expand_as(single)) * live).sum(-1) / live.sum(
                -1
            ).clamp_min(1)
            if not norms:
                grads = torch.autograd.grad(
                    (L * mass).mean(), [r, vec, model.W, model.qu, model.vu], retain_graph=True
                )
                lastgradient = [float(g.norm()) for g in grads]
                assert all(math.isfinite(x) for x in lastgradient)
                analytic = (
                    (full.sigmoid() - y) * mass / len(idx) * (1 - torch.tanh(2 * t).square())
                )[:, None] * data.cf[idx]
                torch.testing.assert_close(analytic, grads[0], rtol=3e-5, atol=2e-7)
            objective = ((L + S) * 0.5 * mass).mean()
            assert torch.isfinite(objective)
            objective.backward()
            norms.append(torch.stack([v.grad.norm() for v in weights.values()]).detach())
            torch.nn.utils.clip_grad_norm_(weights.values(), 1.0, error_if_nonfinite=True)
            opt.step()
    return dict(
        state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        projection=P[1].detach().cpu(),
        scales=P[2].detach().cpu(),
        audit=dict(
            steps=len(norms),
            gradient=lastgradient,
            delta={k: float((x.detach() - initial[k]).norm()) for k, x in weights.items()},
        ),
    )


def single_sources(cases, basis, reader, ref):
    blind = blinded(cases)
    stats = measures(blind, basis, reader, ref, mode="teacher")
    trials = {}
    packed = []
    for case, stat in zip(blind, stats, strict=True):
        groups = defaultdict(list)
        for i, h in enumerate(case.h):
            groups[h[1]].append(i)
        bundle = []
        for indices in groups.values():
            history = tuple(case.h[i] for i in indices)
            key = (case.person, history, case.held, case.q)
            trials.setdefault(key, replace(case, h=history))
            bundle.append((indices, key))
        packed.append((stat, bundle))
    singles = measures(list(trials.values()), basis, reader, ref, mode="teacher") if trials else []
    bykey = dict(zip(trials, singles, strict=True))
    assert all(max(map(abs, v.static)) < 1e-7 for v in singles)
    return [(m, [(ix, bykey[k]) for ix, k in bundle]) for m, bundle in packed]


def training(bank, basis, reader, keep, outer, refit):
    cases = examples(keep, basis.kind)
    lookup = {}
    for key, inside, held in blocks(basis, keep, outer):
        subset = [c for c in cases if outer[f.person_key(c.person)] == key]
        mat = single_sources(subset, basis, reader, refit(inside))
        lookup.update(zip(map(id, subset), mat, strict=True))
    rows = [lookup[id(c)] for c in cases]
    return tensors(bank, cases, rows)


def tensors(bank, cases, packed):
    n = len(cases)
    H = max(1, max(len(c.h) for c in cases))
    G = max(1, max(len(g) for m, g in packed))

    base = []
    live = []
    edge = []
    source = []
    cs = []
    cf = []
    single = []

    def pad(x, total, fill=0):
        return list(x) + [fill] * (total - len(x))

    counter = Counter((c.person, c.held) for c in cases)
    people = Counter(owner for owner, _ in counter)
    if not any(c.h for c in cases):
        raise ValueError("No independent history links in a nested training cohort")
    safe = next(bank.index[c.h[0][2], c.q] for c in cases if c.h)
    for c, (v, groups) in zip(cases, packed, strict=True):
        base.append(v.base)
        h = len(c.h)
        cf.append(pad(v.scale[:h], H))
        edge.append(pad([bank.index[i[2], c.q] for i in c.h], H, safe))
        row = [0] * H
        scale = [0.0] * H
        for g, (ix, s) in enumerate(groups):
            for b, i in enumerate(ix):
                row[i] = g
                scale[i] = s.scale[b]
        cs.append(scale)
        source.append(row)
        live.append(pad([1.0] * len(groups), G))
        single.append(pad([s.base for _, s in groups], G))

    def T(x):
        return torch.as_tensor(x, device=bank.device)

    den = [1.0 / (counter[c.person, c.held] * people[c.person] * len(people)) for c in cases]
    w = T(den)
    assert abs(w.sum().item() - 1) < 1e-5
    edges = T(edge)
    assignment = F.one_hot(T(source), G).float()
    y = None if cases[0].target is None else T([float(c.target) for c in cases])
    assert all((c.target is None) == (y is None) for c in cases)
    return SimpleNamespace(
        n=n,
        base=T(base),
        live=T(live),
        assign=assignment,
        weight=w,
        single=T(single).float(),
        cf=T(cf).float(),
        cs=T(cs).float(),
        edge=edges,
        y=y,
        menus=sorted(set([c.q for c in cases] + [h[2] for c in cases for h in c.h])),
    )

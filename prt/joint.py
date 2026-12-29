"""Source-verified semantic evidence and a jointly trained native reread."""

import math
from types import SimpleNamespace as Record

import torch
from torch.nn import functional as F

from . import context as base


def shrink(G, A, D):
    return (G.clamp_min(0) / (A + D.sqrt()).clamp_min(torch.finfo(D.dtype).eps)).clamp_max(1.0)


def support(data, minus, full):
    p = data.proof
    n, _, g = data.t.assign.shape
    delta = full[:, None, None].double().sigmoid() - minus.double().sigmoid()
    gain = base.brier_gain(minus.double(), full[:, None, None].double(), p.label[:, None, None])
    vals = torch.stack([gain, gain.abs(), delta.square()], -1)[p.src, p.g] * p.mass[:, None, None]
    G, A, D = torch.segment_reduce(vals[p.order], "sum", lengths=p.sizes).unbind(-1)
    confidence = shrink(G, A, D).float()
    # This quantity concerns a whole source and its original slot, before transporting it.
    by_group = confidence.new_zeros(n * g, 4).index_copy(0, p.dest, confidence).view(n, g, 4)
    return data.t.assign @ by_group


def query_pair(query):
    return torch.cat((query, query), dim=-1) * (0.5 / math.sqrt(2))


def geometry(donor, match, query, exposure):
    left, right = donor.chunk(2, dim=-1)
    one, sim1 = base.geometry(left, match, query, exposure)
    two, sim2 = base.geometry(right, match, query, exposure)
    return torch.cat((one, two), dim=-1) / math.sqrt(2), (sim1 + sim2) * 0.5


def left_projection(t, lookup, p, warm):
    return torch.cat((base.bounded(p[0][t.h] @ warm.W), lookup[t.h]), dim=-1)


def propose(bank, t, head, lookup, p, warm):
    donor = left_projection(t, lookup, p, warm)
    match = base.links(bank.parts[t.h], bank.parts[t.q])
    query = lookup[t.q]
    left, _ = geometry(donor, match, query, t.gain)
    initial = base.anchor(t, head)
    trial = base.resolve(t, head, match.transpose(-1, -2) @ left, query_pair(query))
    features = base.features(query_pair(query), match, left, trial, initial)
    return Record(L=donor, T=match, F=features, initial=initial)


def trial_predictions(bank, data, head, lookup, p, warm):
    blind = data.proof.t
    proof = propose(bank, blind, head, lookup, p, warm)
    query = lookup[blind.q]
    left, _ = geometry(proof.L, proof.T, query, blind.gain)
    # The same neutral pre-write is used for the full and withdrawn measurement.
    return base.withdraw(blind, head, 0.75 * left, proof.T, query_pair(query))


@torch.no_grad()
def prepare(bank, data, heads, seed, start, menus, audit=False):
    warm, p = base.load_start(bank, seed, start, menus)
    t = data.t
    ids = torch.cat((t.q, t.h[t.assign.sum(-1) > 0])).unique()
    raw, _ = base.read(bank, warm, p, ids)
    lookup = raw.new_zeros(len(bank.loc), 4, 16)
    lookup[ids] = base.bounded(raw)
    frozen = propose(bank, t, heads[0], lookup, p, warm)
    if data.proof is None:
        frozen.trust = t.base.new_zeros(t.h.shape + (4,))
        frozen.E = t.base.new_zeros(t.h.shape + (4, 4))
    else:
        proof = data.proof
        assert torch.isin(proof.t.q, ids).all()
        assert torch.isin(proof.t.h[proof.t.assign.sum(-1) > 0], ids).all()
        without, with_all = trial_predictions(bank, data, heads[1], lookup, p, warm)
        frozen.trust = support(data, without, with_all)
        evidence = base.summarize(data, without, with_all)
        frozen.E = (t.assign @ evidence.flatten(2)).reshape(*t.h.shape, 4, 4)
        if audit:
            truth = proof.label
            try:
                proof.label = 1 - truth
                flipped = trial_predictions(bank, data, heads[1], lookup, p, warm)
                torch.testing.assert_close(flipped, (without, with_all))
                opposite = support(data, *flipped)
                assert torch.isfinite(opposite).all()
                # The teacher may assign zero credit to both label patterns.
            finally:
                proof.label = truth
    assert not ((frozen.trust > 0) & (frozen.E[..., 0] < 0)).any()
    assert not (frozen.trust.flatten(1).any(1) & ((t.assign.sum(1) > 0).sum(1) < 2)).any()
    assert all(torch.isfinite(v).all() and not v.requires_grad for v in vars(frozen).values())
    return Record(
        t=t, f=frozen, head=heads[0], warm=warm, P=p, weight=data.weight, persons=data.persons
    )


def resolve_pair(bank, model, bundle, rows=None, flip=False):
    t, f = (
        (bundle.t, bundle.f)
        if rows is None
        else (base.take(bundle.t, rows), base.take(bundle.f, rows))
    )
    rate = base.route(f, model, True)
    weight = rate * f.trust
    cue = (rate * f.E[..., 0] * (f.trust > 0))[..., None] * f.T * t.gain[:, :, None, None]
    reader = model.merge(bundle.warm)
    guided, peak = base.read(bank, reader, bundle.P, t.q, t.h, cue, flip=flip)
    neutral, _ = base.read(bank, reader, bundle.P, t.q, t.h, torch.zeros_like(cue), flip=flip)

    def reapply(raw):
        Q = base.bounded(raw)
        left, _ = geometry(f.L, f.T, Q, t.gain)
        X = base.transport(left, f.T, weight)
        z = base.resolve(t, bundle.head, X, query_pair(Q))
        return z, X

    full, X = reapply(guided)
    plain, _ = reapply(neutral)
    return Record(
        full=full,
        plain=plain,
        read=guided,
        unprompted=neutral,
        peak=peak,
        rate=rate,
        weight=weight,
        X=X,
        initial=f.initial,
    )


def objective(z, y, weight):
    full = F.binary_cross_entropy_with_logits(z.full.z, y, reduction="none")
    unprompted = F.binary_cross_entropy_with_logits(z.plain.z, y, reduction="none")
    difference = (z.full.z.sigmoid() - y).square() - (z.plain.z.detach().sigmoid() - y).square()
    return (weight * (full + 0.5 * unprompted + 0.5 * difference.clamp_min(0))).sum()


def train(bank, packs, seed):
    torch.manual_seed(seed)
    model = base.Update(bank.a).to(bank.device)
    init = {k: p.detach().clone() for k, p in model.named_parameters()}
    optimizer = torch.optim.AdamW(
        [
            dict(params=[model.qd, model.qu, model.vd, model.vu], lr=0.0003),
            dict(params=[model.gate, model.focus], lr=0.01),
        ],
        weight_decay=0.01,
    )
    people = sum(b.persons for b in packs)
    training_rows = sum(len(b.y) for b in packs)
    random = torch.Generator().manual_seed(seed)
    checks = None
    steps = 0
    feedback_rows = 0
    for b in packs:
        assert b.weight.shape == b.y.shape and ((b.y == 0) | (b.y == 1)).all()
        feedback_rows += int(b.f.trust.flatten(1).any(1).sum())
    for epoch in range(2):
        batches = [
            (b, i) for b in packs for i in torch.randperm(len(b.y), generator=random).split(64)
        ]
        for j in torch.randperm(len(batches), generator=random).tolist():
            batch, ids = batches[j]
            y = batch.y[ids]
            weight = batch.weight[ids] * (batch.persons / people) * (training_rows / 64)
            optimizer.zero_grad(set_to_none=True)
            z = resolve_pair(bank, model, batch, ids)
            if checks is None or min(checks) == 0:
                final_only = (
                    weight * F.binary_cross_entropy_with_logits(z.full.z, y, reduction="none")
                ).sum()
                details = torch.autograd.grad(
                    final_only,
                    [z.read, z.rate, model.qu, model.vu, model.focus, model.gate],
                    retain_graph=True,
                )
                norms = [float(g.norm()) for g in details]
                assert all(math.isfinite(n) for n in norms)
                checks = norms if checks is None else list(map(max, zip(checks, norms)))
            loss = objective(z, y, weight)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
    delta = {k: float((v.detach() - init[k]).norm()) for k, v in model.named_parameters()}
    if (
        feedback_rows == 0
        or not checks
        or min(checks) <= 0
        or not all(math.isfinite(v) and v > 0 for v in delta.values())
    ):
        raise ValueError(
            "A verified gradient or parameter update is missing in this fit. Supply more diverse independent sources."
        )
    return dict(
        state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        audit=dict(
            seed=seed,
            episodes=training_rows,
            persons=people,
            participants=feedback_rows,
            steps=steps,
            prediction_gradient=checks,
            delta=delta,
        ),
    )


@torch.no_grad()
def predict(bank, model, bundle, audit=False):
    s = resolve_pair(bank, model, bundle)
    silent = s.X.flatten(1).abs().amax(1) == 0
    assert torch.equal(s.full.z[silent], s.initial[silent])
    assert not ((s.full.z < 0) != (s.plain.z < 0))[s.peak == 0].any()
    if audit:
        rows = torch.arange(min(len(bundle.t.q), 48))
        fwd, rev = (
            resolve_pair(bank, model, bundle, rows, flip=reversed_order)
            for reversed_order in (False, True)
        )
        torch.testing.assert_close(fwd.read, -rev.read, atol=7e-4, rtol=8e-4)
        q = base.take(bundle.t, rows)
        inverse = Record(**{**vars(q), "base": -q.base, "k": -q.k, "static": -q.static})
        replay = base.resolve(inverse, bundle.head, fwd.X, -query_pair(base.bounded(fwd.read))).z
        torch.testing.assert_close(replay, -fwd.full.z, atol=1e-5, rtol=1e-5)
        actual = float((s.full.z - s.plain.z).abs().max())
        assert s.peak.max() > 0 and actual > 0
        print("READER CHECK", float(s.peak.max()), actual, flush=True)
    out = dict(
        replay=s.initial,
        ours=s.full.z,
        plain=s.plain.z,
        silent=silent,
        peak=s.peak,
        history=(bundle.t.assign.sum(1) > 0).sum(1),
        old_shift=s.full.old_only - s.initial,
        added=s.full.z - s.full.old_only,
        weight=s.weight.sum((1, 2)),
    )
    assert all(torch.isfinite(v).all() for v in out.values())
    return out

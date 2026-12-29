"""Mechanism invariants, synthetic tensors only."""

import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from prt import fusion as f
from prt import transfer as ctx


def exercise():
    torch.manual_seed(625)
    n, h = 9, 6
    src = torch.tensor([[0, 0, 1, 2, 3, -1]] * n)
    days = torch.tensor([[1, 1, 2, 3, 4, -1]] * n)
    valid = F.pad(src >= 0, (0, 1), value=True)
    assign = F.one_hot(src.clamp_min(0), 4).float() * (src >= 0)[..., None]
    mass = (assign / assign.sum(1, keepdim=True).clamp_min(1)).sum(-1)
    votes = torch.randint(0, 2, (n, h)).float()
    text = torch.randn(n, h + 1, 48)
    attr = torch.randn(n, h + 1, 10)
    public, cold, a, d = torch.randn(4, n, h + 1) * valid
    u = attr[:, :, :1] * valid[..., None]
    e = dict(b=cold, stable=u @ u.mT, assign=assign, rho=mass, y=votes)
    t = torch.rand(n, 9)
    t[0, 1:7] = 0
    t[1, 8] = 0
    t[2] = 0
    cal = torch.rand(n)

    def call(e=e, public=public, a=a, d=d, text=text, attr=attr, src=src):
        return f.build(e, public, cal, a, d, t, text, attr, src, True)[0]

    b = call()
    assert torch.equal(f.fraction(t)[:3], torch.tensor([0.0, 1.0, 0.0]))
    assert torch.allclose(f.fraction(t), f.fraction(torch.cat([t[:, :7].flip(1), t[:, 7:]], 1)))
    assert torch.linalg.eigvalsh(b["stable"].double()).min() > -3.0e-6
    ref = ctx.conditioned_stable(e, public, cal[:, None], text)
    torch.testing.assert_close(f.plain(b)[[0, 2]], f.plain(ref)[[0, 2]])
    p = b["b"][:, :-1].sigmoid()
    D = mass * p * (1 - p)
    G = b["stable"][:, :-1, :-1]
    k = b["stable"][:, :-1, -1]
    r = mass * (votes - p)
    direct = b["b"][:, -1] + (
        torch.linalg.solve(torch.eye(h) + D[:, :, None] * G, r[..., None]).squeeze(2) * k
    ).sum(-1)
    torch.testing.assert_close(f.plain(b), direct)
    for temporal in (False, True):
        base = ctx.source_trials(b, src, days, temporal)
        for j in range(h - 1):
            exclude = (src == src[:, j : j + 1]) | (src < 0)
            if temporal:
                exclude |= days >= days[:, j : j + 1]
            alt = ctx.source_trials(
                call({**e, "y": torch.where(exclude, 1 - votes, votes)}), src, days, temporal
            )
            for x, y in zip(base, alt):
                assert torch.equal(x[:, j], y[:, j])
            # Physical rebuild from legal sources only; last menu is now old receiver j.
            keep = (~exclude[0]).nonzero().flatten()
            index = torch.cat((keep, torch.tensor([j])))
            es = dict(
                b=cold[:, index],
                stable=e["stable"][:, index][:, :, index],
                assign=assign[:, keep],
                rho=mass[:, keep],
                y=votes[:, keep],
            )
            reduced = call(
                es,
                public[:, index],
                a[:, index],
                d[:, index],
                text[:, index],
                attr[:, index],
                src[:, keep],
            )
            torch.testing.assert_close(f.plain(reduced), base[2][:, j], rtol=2.0e-5, atol=3.0e-6)
    flip = torch.where(torch.rand_like(d) > 0.5, 1.0, -1.0)
    out = call(
        dict(
            e,
            b=e["b"] * flip,
            stable=e["stable"] * flip[..., None] * flip[:, None, :],
            y=torch.where(flip[:, :-1] > 0, votes, 1 - votes),
        ),
        public * flip,
        a * flip,
        d * flip,
        text * flip[..., None],
        attr * flip[..., None],
    )
    torch.testing.assert_close(f.plain(out), direct * flip[:, -1], rtol=2.0e-5, atol=3.0e-6)

    return SimpleNamespace(
        n=n,
        h=h,
        call=call,
        e=e,
        public=public,
        cal=cal,
        a=a,
        d=d,
        t=t,
        text=text,
        attr=attr,
        src=src,
        days=days,
        direct=direct,
        out=out,
        b=b,
    )


class TransferTests(unittest.TestCase):
    def test_history_exclusion(self):
        exercise()

"""Synthetic checks only, no scoring of fit examples."""

import unittest
from types import SimpleNamespace
from types import SimpleNamespace as NS

import torch
from torch.nn import functional as F

from prt import exposure as x
from prt import fusion as f
from prt import reader as r
from prt import transfer as t
from tests.reference import ReferenceReader
from tests.test_transfer import exercise as history_case


def exercise():
    check = history_case()
    torch.manual_seed(626)
    context = torch.tensor(
        [[[1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], [[1.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]
    )
    mask = torch.ones(2, 2, dtype=torch.bool)
    rho = torch.ones(2, 2)
    g = x.innovation(context, rho, mask)
    torch.testing.assert_close(g, torch.tensor([[0.5, 0.0], [0.0, 0.0]]))
    assert torch.equal(x.innovation(context, rho, ~mask), torch.ones_like(g))
    gg = x.innovation(
        context[:, [0, 0, 1, 2]],
        rho[:, [0, 0, 1]] * torch.tensor([0.5, 0.5, 1.0]),
        mask[:, [0, 0, 1]],
    )
    torch.testing.assert_close(gg, g[:, [0, 0, 1]])
    assert torch.equal(x.innovation(torch.zeros_like(context), rho, mask), torch.zeros_like(rho))
    assert torch.equal(
        x.innovation(context, rho, torch.tensor([[1, 0], [0, 1]], dtype=torch.bool)),
        torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
    )

    key = NS(person="user", history=[("k", "s", 1, 1, 0)], queries=[("l", "q", 2, 0)])
    scope = x.inventory([key])
    history = (("k", "s", 1, 0, 0), ("other", "s", 3, 1, 0), ("last", "m", 9, 0, 0))
    group = [NS(person=p, h=history, held="target", target=None) for p in ["user", "new"]]
    src = torch.tensor([[0, 0, 1, -1]] * 2)
    flags = x.used_sources(group, src, scope)
    assert flags.tolist() == [[True, True, False, False], [False] * 4]
    group[0].held = "s"
    try:
        x.used_sources(group, src, scope)
    except AssertionError:
        pass
    else:
        raise AssertionError("source leak")

    n = check.n
    h = check.h
    ones = torch.ones(n, h)
    e = check.call()
    full = x.rebalance(e, check.text, ones)
    ab = x.rebalance(e, check.text, 0 * ones)
    orig = f.build(
        check.e,
        check.public,
        check.cal,
        check.a,
        check.d,
        check.t,
        check.text,
        check.attr,
        check.src,
        False,
    )[0]
    assert torch.equal(full["b"], e["b"]) and torch.equal(ab["b"], orig["b"])
    count = n * (h + 1)
    ids = torch.arange(count).reshape(n, h + 1)
    data = dict(
        mask=torch.ones(count, 2, 4, dtype=torch.bool),
        prefix=F.normalize(torch.randn(count, 2, 4, 12), dim=-1),
        text=check.text.reshape(count, -1),
        attrs=F.normalize(check.attr.reshape(count, -1), dim=-1),
        context=F.normalize(torch.randn(count, 10), dim=-1),
    )

    def read(cls, packet):
        a = object.__new__(cls)
        a.__dict__.update(data)
        a.read_difference = lambda ids, route, ok: (
            data["prefix"][route[:, 0], 0] * ok[:, None, None]
        )
        return a({**packet, "purged": e}, ids, check.src, check.days, False, None)

    ref = read(ReferenceReader, e)
    for s, z in zip(ref, read(r.Reader, full)):
        assert torch.equal(s, z)
    score, extra, valid, _ = read(r.Reader, ab)
    assert torch.equal(score, f.plain(orig)) and not valid.any() and not extra.any()
    assert ref[2].any() and ref[1].abs().sum() > 0
    diffs = torch.ones(n, h + 1, 4, 2)
    credit = torch.ones(n, 4, 4)
    valid = torch.ones(n, 4, dtype=torch.bool)
    args = (e, ids, diffs, data["mask"][ids], credit, valid)
    w = ones.clone()
    w[:, :2] = 0
    route, ok = r.rank_anchor(*args, w)
    assert ok.all() and torch.equal(route[:, 0], ids[:, 2])
    S = torch.rand(n, h)
    trial = x.rebalance(e, check.text, S)
    for a, b in zip(
        t.source_trials(e, check.src, check.days, True),
        t.source_trials(trial, check.src, check.days, True),
    ):
        assert torch.equal(a, b)
    V = torch.randn(n, h, 8)
    kernel = V @ V.mT
    assert (
        torch.linalg.eigvalsh(
            S[:, :, None].double() * kernel.double() * S[:, None, :].double()
        ).min()
        > -1.0e-5
    )

    return SimpleNamespace(route=route, g=g, trial=trial, ref=ref, score=score, read=read, r=r)


class ReaderTests(unittest.TestCase):
    def test_reader_limits(self):
        exercise()

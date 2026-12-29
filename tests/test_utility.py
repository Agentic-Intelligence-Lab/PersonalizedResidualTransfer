"""Synthetic mechanics only. No registered labels or benchmark evaluation."""

import unittest
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch

from prt import residual as B
from prt import utility as joint


def exercise():
    torch.set_num_threads(1)
    torch.manual_seed(621)

    @dataclass
    class Case:
        key: str
        held: str
        h: tuple
        q: int
        target: int | None

    rows = (("x", "g1", 0, 1, 0), ("y", "g1", 1, 0, 1), ("u", "g2", 3, 1, 2))
    current = Case("q", "new", rows, 8, 1)
    for i, row in enumerate(rows):
        before = B.reference_case(current, row)
        changed = tuple(
            (k, g, q, 1 - y, d) if g == row[1] else (k, g, q, y, d) for k, g, q, y, d in rows
        )
        after = B.reference_case(replace(current, h=changed, target=0), changed[i])
        assert before == after and before.target is None and all(x[1] != row[1] for x in before.h)

    request = [current, replace(current, q=11), replace(current, q=12)]
    emit = [request[1], request[2], request[0]]
    p = B.restore_order(request, emit)
    assert torch.equal(torch.tensor([11, 12, 8])[p], torch.tensor([8, 11, 12]))
    try:
        B.restore_order(request, [request[1], request[1], request[0]])
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate prediction was not rejected")

    n, h, s = 10, 5, 3
    features = torch.randn(n, h + 1, 30)
    attrs = torch.randn(n, h + 1, 10)
    live = torch.ones(n, h + 1, dtype=torch.bool)
    D = B.kernels(features, attrs, live)
    assert torch.linalg.eigvalsh(D.double()).min() > -1e-6
    assign = torch.nn.functional.one_hot(torch.tensor([0, 0, 1, 2, 3]).expand(n, -1)).float()
    rho = (assign / assign.sum(1, keepdim=True)).sum(-1)
    y = torch.randint(0, 2, (n, h)).float()
    p = torch.rand(n, h, s) * 0.6 + 0.2
    prior = torch.randn(n, s)
    pack = (prior, D, p, y, rho, assign)
    t = torch.rand(7)
    actual = B.full_prior(pack, t)
    assert torch.equal(B.full_prior(pack, t * 0), prior)
    assert torch.equal(B.full_prior((prior, D, p, y, rho * 0, assign * 0), t), prior)
    G = (D * t[None, :, None, None]).sum(1)
    d = rho[:, None, :] * p.mT * (1 - p.mT)
    r = rho[:, None, :] * (y[:, None, :] - p.mT)
    reference = prior + (
        torch.linalg.solve(
            torch.eye(h) + d[..., None] * G[:, None, :-1, :-1], r[..., None]
        ).squeeze(-1)
        * G[:, None, :-1, -1]
    ).sum(-1)
    torch.testing.assert_close(actual, reference)
    deleted = B.solve(prior, G, p, y, rho, assign)
    for g in range(assign.shape[-1]):
        torch.testing.assert_close(
            deleted[:, g], B.full_prior((prior, D, p, y, rho * (1 - assign[..., g]), assign), t)
        )
    sign = torch.where(torch.rand(n, h + 1) > 0.5, 1.0, -1.0)
    ref = B.full_prior(
        (
            prior * sign[:, -1:],
            D * sign[:, None, :, None] * sign[:, None, None, :],
            torch.where(sign[:, :-1, None] > 0, p, 1 - p),
            torch.where(sign[:, :-1] > 0, y, 1 - y),
            rho,
            assign,
        ),
        t,
    )
    torch.testing.assert_close(ref, actual * sign[:, -1:], atol=2e-6, rtol=1e-6)
    labels = (actual.mean(1) > 0).float()
    weight = torch.ones(n) / n

    direction = torch.randn(n, h + 1)
    packed = (*pack, direction)
    theta = joint.fit([(packed, labels, weight)])
    assert torch.isfinite(theta).all() and (theta[:8] >= 0).all() and theta.max() > 0

    with_time = tuple((*row[:4], day) for row, day in zip(rows, (1, 2, 2), strict=True))
    chronological = replace(current, h=with_time)
    assert B.reference_case(chronological, with_time[0], True).h == ()
    assert B.reference_case(chronological, with_time[-1], True).h == (with_time[0],)
    assert B.reference_case(chronological, with_time[-1], False).h == with_time[:2]

    t9 = torch.cat((t, torch.zeros(2)))
    assert torch.equal(joint.full_prior(packed, t9), B.full_prior(pack, t))
    assert torch.equal(joint.full_prior(packed, t9 * 0), prior)
    t9[-2:] = torch.tensor([0.55, -0.47])
    z = joint.full_prior(packed, t9)
    swap_pack = (
        prior * sign[:, -1:],
        D * sign[:, None, :, None] * sign[:, None, None, :],
        torch.where(sign[:, :-1, None] > 0, p, 1 - p),
        torch.where(sign[:, :-1] > 0, y, 1 - y),
        rho,
        assign,
        direction * sign,
    )
    torch.testing.assert_close(
        joint.full_prior(swap_pack, t9), z * sign[:, -1:], atol=3e-6, rtol=2e-6
    )
    shared, K, prob = joint.scores(packed, t9)
    t0 = t9.clone()
    t0[7] = 0
    g = G[:, :-1, :-1]
    k = G[:, :-1, -1]
    dd = (rho[:, :, None] * prob * (1 - prob)).mT
    J = torch.eye(h) + dd[..., None] * g[:, None]
    hvec = torch.linalg.solve(J, (dd * direction[:, None, :-1])[..., None]).squeeze(-1)
    c0 = torch.linalg.solve(J, (rho[:, None] * (y[:, None] - prob.mT))[..., None]).squeeze(-1)
    gain = (
        (direction[:, -1:] - (k[:, None] * hvec).sum(-1))
        * t9[7]
        * (direction[:, None, :-1] * c0).sum(-1)
        / (1 + t9[7] * (direction[:, None, :-1] * hvec).sum(-1))
    )
    torch.testing.assert_close(z - joint.full_prior(packed, t0), gain, atol=2e-6, rtol=2e-6)
    assert torch.equal(joint.full_prior((*pack[:4], rho * 0, assign * 0, direction), t9), shared)

    return SimpleNamespace(D=D, actual=actual, theta=theta)


class UtilityTests(unittest.TestCase):
    def test_joint_solve(self):
        exercise()

"""Numerical reference tests for the source-verified contextual update."""

import unittest
from types import SimpleNamespace

import torch
from torch.nn.functional import one_hot

from prt import context, evidence, joint
from prt.bank import HostRows
from prt.data import Case


class ContextTests(unittest.TestCase):
    def test_block_withdrawal(self):
        # Two comparisons from the same source must disappear together.
        generator = torch.Generator().manual_seed(73)

        def draw(*dims):
            return torch.randn(dims, dtype=torch.double, generator=generator)

        n, h, s, d = 2, 3, 4, 5
        assign = one_hot(torch.tensor([[0, 0, 1], [0, 1, 1]])).double()
        a = draw(n, h, 7)
        t = SimpleNamespace(
            K=a @ a.transpose(1, 2),
            D=draw(n, h).sigmoid(),
            base=draw(n),
            k=draw(n, h, s),
            r=draw(n, h),
            assign=assign,
            static=draw(n, s),
        )
        head = (draw(s), 0.65)
        left = draw(n, h, s, d) * 0.2
        link = draw(n, h, s, s).softmax(-1)
        query = draw(n, s, d)
        for within in (True, False):
            t.within = torch.full((n,), within)
            minus, full = context.withdraw(t, head, left, link, query)
            for i in range(n):
                for g in range(2):
                    for j in range(5):
                        L = left[i].clone()
                        if j < 4:
                            L[assign[i, :, g].bool(), j] = 0
                        x = torch.einsum("hij,hid->hjd", link[i], L).flatten(1)
                        new = x @ x.T
                        if within:
                            new = new * (assign[i] @ assign[i].T)
                        matrix = torch.eye(h, dtype=x.dtype) + torch.diag(t.D[i]) @ (t.K[i] + new)
                        c = torch.linalg.inv(matrix) @ t.r[i]
                        old = c @ t.k[i]
                        old[1] = 0.025 * (old[1] / head[1]).clamp(-4, 4)
                        expected = t.base[i] + 0.5 * torch.tanh(
                            2 * (old @ head[0] + c @ x @ query[i].flatten())
                        )
                        torch.testing.assert_close(
                            expected, minus[i, g, j] if j < 4 else full[i], rtol=1e-10, atol=1e-10
                        )

    def test_hold_entire_origin(self):
        hist = (("h1", "a", 1, 1, 0), ("h2", "b", 2, 0, 0), ("h3", "a", 3, 0, 0))
        c = Case("p", "q", "c", hist, 4, None, 1.0, False)
        held = evidence.verify_drop(c, 0)
        self.assertEqual(held.h, (hist[1],))
        self.assertIsNone(held.target)
        self.assertEqual((held.held, held.q), ("a", 1))

    def test_support_and_gain(self):
        before = torch.tensor([0.0, 0.3, 0.0, 0.0], dtype=torch.double)
        after = torch.tensor([1.0, -0.3, 0.0, -0.1], dtype=torch.double)
        y = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.double)
        expected = (before.sigmoid() - y) ** 2 - (after.sigmoid() - y) ** 2
        torch.testing.assert_close(context.brier_gain(before, after, y), expected)
        confidence = joint.shrink(
            expected, expected.abs(), (before.sigmoid() - after.sigmoid()) ** 2
        )
        self.assertTrue(bool(((confidence > 0) == (expected > 0)).all()))
        self.assertTrue(bool((confidence <= 1).all()))

    def test_cache(self):
        data = torch.arange(48).reshape(8, 2, 3).to(torch.bfloat16)
        cache = HostRows(data.shape, data.dtype)
        cache[0:3] = data[:3]
        ix = torch.tensor([[2, 1, 7], [5, 2, 0]])
        self.assertRaises(ValueError, cache.__getitem__, ix)
        cache[3:8] = data[3:]
        self.assertTrue(torch.equal(cache[ix], data[ix]))

"""Shared mean and individual variance along the same fitted utility direction."""

import torch
from torch.nn import functional as F

from prt import residual


def scores(pack, t):
    prior, components, p0, votes, rho, source, direction = pack
    theta, variance, mean = t[:7], t[7], t[8]
    # Retain the precise base probabilities at zero while preserving the derivative.
    shift = mean * direction[:, :-1, None]
    factor = shift.exp()
    prob = p0 * factor / (1 - p0 + p0 * factor)
    kernel = (components * theta[None, :, None, None]).sum(1)
    kernel = kernel + variance * direction[:, :, None] * direction[:, None, :]
    shared = prior + mean * direction[:, -1:]
    return shared, kernel, prob


def full_prior(pack, t):
    shared, kernel, prob = scores(pack, t)
    return residual.solve(shared, kernel, prob, pack[3], pack[4]).squeeze(1)


def fit(packets):
    t = packets[0][0][0].new_zeros(9, requires_grad=True)
    optimizer = torch.optim.Adam([t], lr=0.035)
    total = sum(float(w.sum()) for _, _, w in packets)
    for _ in range(55):
        optimizer.zero_grad(set_to_none=True)
        for pack, target, w in packets:
            prior, _, _, votes, rho, source, _ = pack
            shared, kernel, prob = scores(pack, t)
            after = residual.solve(shared, kernel, prob, votes, rho).squeeze(1)
            without = residual.solve(shared, kernel, prob, votes, rho, source)
            sign = 2 * target[:, None] - 1
            increase = F.softplus(-sign * after) - F.softplus(-sign * prior)
            harm = increase.relu() * (sign * prior > 0)
            marginal = (
                F.softplus(-sign[:, None] * after[:, None]) - F.softplus(-sign[:, None] * without)
            ).relu()
            active = (source.sum(1) > 0).float()
            penalty = (marginal.mean(-1) * active).sum(1) / active.sum(1).clamp_min(1)
            (w @ ((increase + 0.5 * harm).mean(1) + 0.25 * penalty) / total).backward()
        (0.004 * t.square().sum()).backward()
        assert torch.isfinite(t.grad).all()
        optimizer.step()
        with torch.no_grad():
            t[:8].clamp_(0, 2)
            t[8].clamp_(-2, 2)
    return t.detach().cpu()

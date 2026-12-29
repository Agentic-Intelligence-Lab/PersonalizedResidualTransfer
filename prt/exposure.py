"""An exposure-aware conditional read. No outcome, benchmark, split or backbone input."""

import torch
from torch.nn import functional as F

from prt.memory import evaluate
from prt.transfer import similar


def inventory(rows):
    # Keys, not labels. Aliases in this deployment were already closed by load_data.
    return frozenset((r.person, x[1]) for r in rows for x in (*r.history, *r.queries))


def used_sources(group, source, inventory):
    flags = []
    for r in group:
        assert r.target is None and all(h[1] != r.held for h in r.h)
        seen = [(r.person, v[1]) in inventory for v in r.h]
        flags.append(seen + [False] * (source.size(1) - len(seen)))
    used = torch.tensor(flags, device=source.device, dtype=torch.bool)
    assert not (used & (source < 0)).any()
    return used


def innovation(context, rho, used):
    assert context.shape[:2] == (rho.shape[0], rho.shape[1] + 1)
    assert used.shape == rho.shape and used.dtype == torch.bool
    # The source mean uses only legal history. Its length is not a learned parameter.
    h = F.normalize(context.double(), dim=-1)
    past = h[:, :-1]
    mean = ((rho.double() * used)[..., None] * past).sum(1, keepdim=True)
    norm = mean.norm(dim=-1, keepdim=True)
    u = torch.where(norm > 0, mean / norm.clamp_min(torch.finfo(mean.dtype).tiny), 0.0)
    residual = h - (h * u).sum(-1, keepdim=True) * u
    sim = (residual[:, :-1] * residual[:, -1:]).sum(-1)
    # Orthogonal and collinear inputs must not select an anchor from roundoff.
    sim = torch.where(sim > 16 * torch.finfo(sim.dtype).eps, sim.clamp_max(1.0), 0.0)
    return torch.where(used, sim, 1.0).to(rho.dtype)


def rebalance(entry, comparisons, factor):
    relevance = similar(comparisons)[:, -1, :-1]
    adjusted = (1 - factor) + factor * relevance
    mass = entry["rho"] * adjusted
    estimate = entry["memory"].estimate(mass[:, None])
    prior = evaluate(entry["raw_b"], entry["public"], estimate)[:, 0]
    return {**entry, "b": prior, "innovation": factor}

"""Whole-source history references and jointly fitted final-decision residuals."""

from dataclasses import replace

import torch
from torch.nn import functional as F


def reference_case(query, item, chronological=False):
    key, source, menu, _, day = item
    if source == query.held:
        raise ValueError("Query source in support")
    support = tuple(v for v in query.h if v[1] != source and (not chronological or v[4] < day))
    return replace(query, key=key, held=source, h=support, q=menu, target=None)


def key(case):
    return case.held, case.q, case.h


def restore_order(requested, emitted):
    """Map length-sorted batches to the original episodes, including distinct shared keys."""
    index = {id(case): i for i, case in enumerate(emitted)}
    if len(index) != len(requested) or len(emitted) != len(requested):
        raise ValueError("Prediction batching duplicated or dropped an episode")
    if {id(case) for case in requested} != set(index):
        raise ValueError("Prediction batching changed the roster")
    return torch.tensor([index[id(case)] for case in requested], dtype=torch.long)


def kernels(features, attributes, present):
    # Each contrast is A minus B. No target or history label enters a feature.
    views = features.unflatten(-1, (6, -1)).transpose(1, 2)
    views = F.normalize(views, dim=-1, eps=1e-7) * present[:, None, :, None]
    attrs = attributes.clone()
    attrs[..., 4:] = 0
    numeric = F.normalize(attrs, dim=-1, eps=1e-7) * present[..., None]
    return torch.cat((views @ views.mT, (numeric @ numeric.mT)[:, None]), dim=1)


def solve(prior, kernel, p, votes, rho, members=None):
    # p contains source-excluded final predictions for old menus, per seed.
    G = kernel[:, :-1, :-1]
    k = kernel[:, :-1, -1]
    if members is None:
        mass = rho[:, None, :, None]
    else:
        # For a marginal B intervention, all A/C evidence stays fixed.
        mass = (rho[:, None, :] * (1 - members.transpose(1, 2)))[:, :, :, None]
    d = (mass * p[:, None] * (1 - p[:, None])).transpose(-2, -1)
    r = (mass * (votes[:, None, :, None] - p[:, None])).transpose(-2, -1)
    J = torch.eye(G.size(-1), device=G.device, dtype=G.dtype) + d[..., None] * G[:, None, None]
    c = torch.linalg.solve(J, r[..., None]).squeeze(-1)
    return prior[:, None] + (c * k[:, None, None]).sum(-1)


def full_prior(pack, theta):
    prior, G, p, votes, rho, _ = pack
    kernel = (G * theta[None, :, None, None]).sum(1)
    return solve(prior, kernel, p, votes, rho).squeeze(1)

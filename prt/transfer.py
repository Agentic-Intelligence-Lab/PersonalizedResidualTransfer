"""Read a persistent utility memory at per-receiver relevance, or read individual sources directly."""

import math

import torch
from torch.nn import functional as F

from prt.data import require
from prt.linear import _solve
from prt.memory import Covariance, Memory, evaluate


def similar(comparisons):
    unit = F.normalize(comparisons.float(), dim=-1)
    return (unit @ unit.transpose(1, 2)).abs().clamp(0, 1)


def conditioned_stable(e, public, personal, comparisons, *, prepared=False):
    covariance = Covariance.from_support(e["assign"], personal=personal is not None)
    if personal is None:
        if comparisons is not None:
            raise ValueError("A utility memory requires a personal estimate")
        return {**e, "covariance": covariance}
    # Calibrate B only where adding it challenges the sign of A. This
    # enters priors and vote residuals before solving either pass.
    direct = e["b"] - public
    conflict = public * direct < 0
    cold = e["b"] - (1 - personal) * direct * conflict
    memory = Memory.write(cold[:, :-1], public[:, :-1], e["y"], e["assign"])
    if comparisons is None:
        # B has no query-dependent routing. The effective per-source mass is one.
        stable = evaluate(cold, public, memory.estimate(e["rho"][:, None]))[:, 0]
        return {**e, "b": stable, "memory": memory, "covariance": covariance}
    relevance = comparisons if prepared else similar(comparisons)
    mass = e["rho"][:, None] * relevance[:, -1:, :-1]
    adjusted = evaluate(cold, public, memory.estimate(mass))[:, 0]
    return {
        **e,
        "b": adjusted,
        "raw_b": cold,
        "public": public,
        "memory": memory,
        "covariance": covariance,
        "personal_relevance": relevance[:, :-1, :-1],
    }


def fit_conflict(packets):
    """One bounded parameter, fit on registered targets with the original solve."""
    raw = torch.ones((), device=packets[0][1].device, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=0.035)
    total = sum(float(v[-1].sum()) for v in packets)
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        for e, public, relevance, target, mass in packets:
            revised = conditioned_stable(e, public, raw, relevance, prepared=True)
            p = revised["b"][:, :-1].sigmoid()
            coefficient = _solve(
                e["stable"][:, :-1, :-1], e["rho"] * p * (1 - p), e["rho"] * (e["y"] - p)
            )
            z = revised["b"][:, -1] + (e["stable"][:, :-1, -1] * coefficient).sum(1)
            losses = F.binary_cross_entropy_with_logits(z, target, reduction="none")
            ((mass @ losses) / total).backward()
        (0.025 * (1 - raw).square()).backward()
        require(bool(torch.isfinite(raw.grad)), "Nonfinite prior calibration")
        opt.step()
        with torch.no_grad():
            raw.clamp_(0, 1)
    return float(raw.detach())


def attribute_residual(values, stable_axes):
    direction = stable_axes[:, None]
    projected = ((values[:, :, None, :] * direction).sum(-1, keepdim=True) * direction).sum(2)
    return values - projected


def stable_attr_axes(fit, stable, attr_size):
    """Express the fitted B linear attribute weight in raw attribute units."""
    weight = fit["params"].get("B")
    if weight is None:
        return torch.zeros((2, attr_size))
    v = weight[1].float().clone()
    v[:4] /= math.sqrt(15)
    v[4:] /= math.sqrt(6)
    # The stable view has the length first coordinate. A zero fitted
    # strength owns no direction in C's attribute representation.
    length = torch.zeros_like(v)
    length[0] = (stable["theta"][0] > 0).float()
    v = v - length * (v * length).sum()
    return torch.stack((length, F.normalize(v, dim=0, eps=1e-7)))


def source_trials(e, source, days, temporal):
    live = source >= 0
    allowed = live[:, :, None] & live[:, None, :] & (source[:, :, None] != source[:, None, :])
    if temporal:
        allowed &= days[:, None, :] < days[:, :, None]
    mass = e["rho"][:, None, :] * allowed
    if "raw_b" in e:
        params = e["memory"].estimate(mass * e["personal_relevance"])
        views = evaluate(e["raw_b"], e["public"], params)
        p = views[:, :, :-1].sigmoid()
        target = views[:, :, :-1].diagonal(dim1=1, dim2=2)
    else:
        p = e["b"][:, None, :-1].sigmoid()
        target = e["b"][:, :-1]
    curvature = mass * p * (1 - p)
    gram = e["stable"][:, :-1, :-1]
    coefficient = _solve(gram[:, None], curvature, mass * (e["y"][:, None] - p))
    before = target + (gram * coefficient).sum(-1)
    verified = allowed.float() @ e["assign"] > 0
    return curvature, coefficient, before, verified


def withdrawal(kernel, family, assignment, curvature, coefficient, covariance):
    """Predict each held receiver after actually removing one donor-family."""
    outputs = []
    for members in assignment.transpose(1, 2).split(2, dim=1):
        retain = 1 - members
        cut = kernel[:, None] + family[:, None] * (retain[..., None] * retain[:, :, None, :] - 1)
        reduced = _solve(
            covariance.support(cut)[:, :, None], curvature[:, None], coefficient[:, None]
        )
        outputs.append((cut * reduced).sum(-1).transpose(1, 2))
    return torch.cat(outputs, dim=-1)


def withdrawal_target(
    kernel, family, assign, curvature, coefficient, query, family_query, covariance
):
    """Re-solve both the historical receiver and its separate blind query."""
    receiver, target = [], []
    for member in assign.transpose(1, 2).split(2, dim=1):
        keep = 1 - member
        cut = kernel[:, None] + family[:, None] * (keep[..., None] * keep[:, :, None, :] - 1)
        crossing = query[:, None] - family_query[:, None] * member
        residual = _solve(
            covariance.support(cut)[:, :, None], curvature[:, None], coefficient[:, None]
        )
        receiver.append((cut * residual).sum(-1).transpose(1, 2))
        target.append((crossing[:, :, None] * residual).sum(-1).transpose(1, 2))
    return torch.cat(receiver, dim=-1), torch.cat(target, dim=-1)


def oriented_gain(
    receiver_before, receiver_without, query_before, query_without, bearings, stable_prior, choice
):
    """Evaluate only the transport direction that this source proposes on q."""
    receiver_move = receiver_before[..., None] - receiver_without
    query_move = query_before[..., None] - query_without
    sign = (2 * choice - 1)[..., None]
    level = stable_prior[..., None] + receiver_without
    improvement = F.softplus(-sign * level) - F.softplus(-sign * (level + receiver_move))
    # Bearings are signed similarities of A-minus-B comparisons. The
    # query's move is recomputed for every receiver *without that source*.
    direction = query_move * bearings[..., None]
    eps = 16 * torch.finfo(receiver_move.dtype).eps
    supported = (
        (query_move.abs() > eps) & (receiver_move.abs() > eps) & (bearings[..., None].abs() > eps)
    )
    consistent = direction * receiver_move > 0
    signed_gain = torch.where(consistent, improvement, -improvement.abs())
    return torch.where(supported, signed_gain, torch.zeros_like(signed_gain))


def evidence_quality(e, geometry, receiver_match, trial, bearings):
    curvature, coefficient, prior, verified = trial
    per_axis = geometry[:, :, :-1, :-1]
    cross = geometry[:, :, :-1, -1]
    kernel = per_axis.sum(1)
    query = cross.sum(1)
    residual = _solve(e["covariance"].support(kernel)[:, None], curvature, coefficient)
    before = (kernel * residual).sum(-1)
    query_before = (query[:, None] * residual).sum(-1)
    sign = 2 * e["y"] - 1
    full_loss = F.softplus(-sign * (prior + before))
    families = (per_axis[:, :4].sum(1), per_axis[:, 4], per_axis[:, 5])
    extracted = withdrawal(
        kernel, families[0], e["assign"], curvature, coefficient, e["covariance"]
    )
    frag_gain = F.softplus(-sign[..., None] * (prior[..., None] + extracted)) - full_loss[..., None]
    frag_alive = (families[0].diagonal(dim1=-2, dim2=-1)[:, None] @ e["assign"]).squeeze(1) > 0
    gains = [frag_gain * frag_alive[:, None]]
    text_without = withdrawal(
        kernel, families[1], e["assign"], curvature, coefficient, e["covariance"]
    )
    text_gain = (
        F.softplus(-sign[..., None] * (prior[..., None] + text_without)) - full_loss[..., None]
    )
    text_alive = (families[1].diagonal(dim1=-2, dim2=-1)[:, None] @ e["assign"]).squeeze(1) > 0
    gains.append(text_gain * text_alive[:, None])
    receiver, target = withdrawal_target(
        kernel,
        families[2],
        e["assign"],
        curvature,
        coefficient,
        query,
        cross[:, 5],
        e["covariance"],
    )
    gains.append(oriented_gain(before, receiver, query_before, target, bearings, prior, e["y"]))
    gain = torch.stack(gains, dim=1)
    source_mass = verified * e["rho"][:, :, None]
    relevance = torch.stack(
        (receiver_match[:, :4].mean(1), receiver_match[:, 4], receiver_match[:, 5]), dim=1
    )
    observed = source_mass[:, None] * relevance[..., None]
    average = (gain * observed).sum(2) / observed.sum(2).clamp_min(1)
    support = source_mass.sum(1)
    confidence = (average / 0.015).tanh() * (support / (1 + support))[:, None]
    slot = torch.einsum("bji,bvji,big->bvjg", residual, per_axis[:, :4], e["assign"])
    slot_loss = F.softplus(
        -sign[:, None, :, None] * (prior + before)[:, None, :, None] + sign[:, None, :, None] * slot
    )
    own = slot_loss - full_loss[:, None, :, None]
    exposed = source_mass[:, None] * receiver_match[:, :4, :, None]
    own_gain = (own * exposed).sum(2) / exposed.sum(2).clamp_min(1)
    credit = torch.cat(
        (
            confidence[:, :1].expand(-1, 4, -1) * (own_gain > 0).to(confidence.dtype),
            confidence[:, 1:],
        ),
        dim=1,
    )
    return credit.transpose(1, 2), support > 0


def attributes_only(e, geometry, receiver_match, trial, bearings):
    curvature, coefficient, prior, verified = trial
    per_axis = geometry[:, :, :-1, :-1]
    cross = geometry[:, :, :-1, -1]
    kernel = per_axis.sum(1)
    query = cross.sum(1)
    residual = _solve(e["covariance"].support(kernel)[:, None], curvature, coefficient)
    before = (kernel * residual).sum(-1)
    query_before = (query[:, None] * residual).sum(-1)
    rv, target = withdrawal_target(
        kernel,
        per_axis[:, 5],
        e["assign"],
        curvature,
        coefficient,
        query,
        cross[:, 5],
        e["covariance"],
    )
    gain = oriented_gain(before, rv, query_before, target, bearings, prior, e["y"])
    mass = verified * e["rho"][:, :, None]
    observed = mass * receiver_match[..., None]
    average = (gain * observed).sum(1) / observed.sum(1).clamp_min(1)
    support = mass.sum(1)
    return ((average / 0.015).tanh() * support / (1 + support))[..., None]


def relation_match(vectors, task):
    unit = F.normalize(vectors, dim=-1)
    contrast = (unit[:, :-1] * unit[:, -1:]).sum(-1).abs()
    return (0.25 + 0.75 * contrast.transpose(1, 2)) * task[:, None]


def contextual_coefficients(vectors, curvature, stable, covariance):
    kernel = sum(v @ v.transpose(1, 2) for v in vectors)
    return _solve(covariance.support(kernel), curvature, stable)

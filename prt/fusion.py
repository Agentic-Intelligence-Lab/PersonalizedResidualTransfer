"""C-independent calibration of the direct utility and the conditional history kernel."""

import torch
from torch.nn import functional as F

from prt import residual as rb
from prt import transfer as ctx
from prt.linear import stable_terms


def fraction(t):
    # Exclude the direction correlated by construction with the shared mean.
    parts = t[..., :7].sort(dim=-1).values
    h = parts[..., :-1].sum(-1)
    denom = h + t[..., 8].square()
    return torch.where(denom > 0, h / denom.clamp_min(torch.finfo(t.dtype).tiny), 0.0)


def build(entry, public, conflict, a, direction, t, features, attrs, source, contextual):
    """No query label here. The same mixture defines history covariance, cross and diagonal."""
    present = F.pad(source >= 0, (0, 1), value=True)
    gate = fraction(t)[:, None]
    families = rb.kernels(features, attrs, present)
    gram = (families * t[:, :7, None, None]).sum(1) + t[:, 7, None, None] * direction[
        ..., None
    ] * direction[:, None, :]
    K = (1 - gate[..., None]) * entry["stable"] + gate[..., None] * gram
    contrast = entry["b"] - public
    cold = entry["b"] - (1 - conflict[:, None]) * contrast * (contrast * public < 0)
    center = (1 - gate) * cold + gate * (a + t[:, 8:9] * direction)
    population = (1 - gate) * public + gate * a
    # Conflict shrinkage applied once. Recompute the memory at the new center.
    base = {**entry, "b": center, "stable": K}
    return ctx.conditioned_stable(base, population, 1.0, features if contextual else None), center


def plain(packet):
    return stable_terms(packet["b"], packet["stable"], packet["rho"], packet["y"])[0]

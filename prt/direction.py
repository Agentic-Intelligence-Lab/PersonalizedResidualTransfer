"""Text and attribute utility in training-source RMS units."""

import torch

from prt.population import dual_logistic, flatten


def attrs(basis):
    values = basis.attrs.clone()
    values[:, :4] /= 15**0.5
    values[:, 4:] /= 6**0.5
    return values


def fit(basis, rows):
    ids, y, mass = flatten(rows)
    pos = basis.pos[ids]
    assert (pos >= 0).all()
    numeric = attrs(basis)[ids]
    gram = basis.train_text[ids[:, None], pos[None, :]].double() + numeric @ numeric.T
    coef = dual_logistic(gram, y, mass * len(ids))
    u = basis.text[ids].T.double() @ coef
    v = numeric.T @ coef
    raw = (basis.text[ids] @ u.float() + numeric @ v).clamp(-10, 10)
    rms = (mass @ raw.square()).sqrt()
    return u, v, rms


def read(basis, weights):
    u, v, rms = weights
    raw = (basis.text @ u.float() + attrs(basis) @ v).clamp(-10, 10)
    # Bound extrapolation of training-scale units and preserve candidate antisymmetry.
    if rms <= 1e-7:
        return torch.zeros_like(raw).float()
    return (raw / rms).clamp(-10, 10).float()


def tags(items, basis):
    return {
        k
        for x in items
        for k in (
            (("s", x[1]),) if basis.kind == "energy" else (("s", x[1]), ("p", basis.origins[x[2]]))
        )
    }


def scope(rows, basis):
    return {r.person for r in rows}, set().union(
        *(tags((*r.history, *r.queries), basis) for r in rows)
    )


def independent(person, keys, used):
    return person not in used[0] and keys.isdisjoint(used[1])

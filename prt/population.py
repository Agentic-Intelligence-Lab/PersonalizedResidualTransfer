"""Population fit, direction estimates and source-balanced cross-validation."""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations

import numpy as np
import torch
from torch.nn import functional as F

from prt.data import require

T = torch.float64


@dataclass(frozen=True)
class Example:
    person: str
    history: tuple
    queries: tuple


def episodes(role, menu_index, kind):
    by_history = {}
    for (person, key, source, menu), hist, y in role:
        history = tuple(
            (key, source, menu_index[item], y, ordinal) for key, source, item, y, ordinal in hist
        )
        sortkey = (
            (lambda x: (x[4], x[0]))
            if kind == "energy"
            else (lambda x: (sha256(f"17:{x[1]}".encode()).digest(), x[0]))
        )
        history = tuple(sorted(history, key=sortkey))
        entry = by_history.setdefault((person, history), [])
        entry.append((key, source, menu_index[menu], y))
    rows = [Example(person, hist, tuple(q)) for (person, hist), q in by_history.items()]
    return rows


def energy_features(pairs):
    values = []
    for _, a, b in pairs:
        rows = []
        for text in (a, b):
            (cost,) = re.findall(r"relative cost is (-?\d+\.\d+)\.", text)
            (event,) = re.findall(
                r"projects (-?\d+\.\d+) kWh of electricity use during the requested hour", text
            )
            bounds = text.split("The minimum and maximum indoor temperatures are ")[1].split(
                "All appliance cycles"
            )[0]
            t = re.findall(r"°C and (-?\d+\.\d+)°C", bounds)
            require(len(t) == 3, "Original electricity schedule fields changed")
            rows.append(np.asarray([float(cost), float(event), max(map(float, t[1:]))]))
        v = (rows[0] - rows[1]) / np.asarray([0.12, 0.20, 0.5])
        values.append(np.concatenate([np.tanh(v), np.sign(v)]))
    return torch.tensor(np.stack(values), dtype=T)


def roster(examples):
    feedback = defaultdict(dict)
    for row in examples:
        for key, origin, i, y, _ in row.history:
            value = (i, origin, y)
            require(feedback[row.person].setdefault(key, value) == value, "History vote drift")
        for key, origin, i, y in row.queries:
            require(y in (0, 1), "Group fit received an unlabelled outcome")
            value = (i, origin, y)
            require(feedback[row.person].setdefault(key, value) == value, "Target vote drift")
    return feedback


def flatten(examples):
    members = roster(examples)
    ids, labels, weights = [], [], []
    for items in members.values():
        counts = Counter(origin for _, origin, _ in items.values())
        for i, origin, y in items.values():
            ids.append(i)
            labels.append(y)
            weights.append(1.0 / (len(members) * len(counts) * counts[origin]))
    require(len(ids) > 0, "Population fit has no allowed source")
    return torch.tensor(ids), torch.tensor(labels, dtype=T), torch.tensor(weights, dtype=T)


RIDGE = 0.01


def ridge(x, y, mass):
    w = x.new_zeros(x.shape[1])
    eye = RIDGE * torch.eye(x.shape[1], dtype=x.dtype)
    for _ in range(24):
        p = (x @ w).sigmoid()
        g = x.T @ (mass * (p - y)) + RIDGE * w
        if g.abs().max() < 1.0e-9:
            break
        dx = torch.linalg.solve(eye + x.T @ ((mass * p * (1 - p))[:, None] * x), g)
        before = (
            mass * torch.nn.functional.binary_cross_entropy_with_logits(x @ w, y, reduction="none")
        ).sum() + 0.5 * RIDGE * w.square().sum()
        step = 1.0
        for _ in range(20):
            z = w - step * dx
            loss = (
                mass
                * torch.nn.functional.binary_cross_entropy_with_logits(x @ z, y, reduction="none")
            ).sum() + 0.5 * RIDGE * z.square().sum()
            if loss <= before:
                w = z
                break
            step *= 0.5
        else:
            break
    return w


def norm(x):
    return F.normalize(x, dim=-1, eps=1.0e-7)


class Basis:
    """Fixed comparison features with user and source exclusions for each fold."""

    def __init__(self, bank, menus, kind, blocks, fit):
        self.kind, self.blocks = kind, blocks
        self.stable_only = True
        self.n = len(menus)
        self.origins = []
        for q, a, b in menus:
            self.origins.append(sha256(" ".join(q.split()).encode()).digest())
        self.same = torch.tensor([a == b for _, a, b in menus])
        self.fitids = flatten(fit)[0].unique()
        self.pos = torch.full((self.n,), -1, dtype=torch.long)
        self.pos[self.fitids] = torch.arange(len(self.fitids))
        if "A" in blocks:
            self.pair = torch.column_stack((bank["b"], bank["x"])).double()
            self.pair[self.same] = 0
        # The contextual reader uses the frozen text and attribute views.
        counts = bank["lengths"].double()
        a, b = counts.T
        length = (a - b) / (torch.minimum(a, b) * 0.1).clamp_min(8.0)
        numeric = (
            energy_features(list(menus)) if kind == "energy" else torch.zeros((self.n, 6), dtype=T)
        )
        self.attrs = torch.column_stack(
            (length.tanh(), length.sign(), length.asinh() / 2, a.log1p() - b.log1p(), numeric)
        )
        self.attrs[self.same] = 0
        i, j = bank["loc"].T
        # Normalize each layer and pooling contrast separately.
        raw = bank["native"]
        self.text = norm((raw[i] - raw[j]).reshape(self.n, 6, -1)).flatten(1) / math.sqrt(6)
        self.text[self.same] = 0
        self.train_text = self.text @ self.text[self.fitids].T

    def train_rows(self, examples, held):
        # One fold owns all votes of each person. Purge shared sources before either fit.
        owners = {r.person for r in held}
        origins = {x[1] for r in held for x in (*r.history, *r.queries)}
        prompts = {self.origins[x[2]] for r in held for x in (*r.history, *r.queries)}
        candidates = [r for r in examples if r.person not in owners]
        # Close links between prompts and sources without linking unrelated questions by owner.
        bad = set(origins)
        if self.kind != "energy":
            edges = {(x[1], self.origins[x[2]]) for r in examples for x in (*r.history, *r.queries)}
            while True:
                size = len(prompts) + len(bad)
                bad.update(o for o, h in edges if h in prompts)
                prompts.update(h for o, h in edges if o in bad)
                if len(prompts) + len(bad) == size:
                    break
        out = []
        for r in candidates:
            h = tuple(x for x in r.history if x[1] not in bad)
            q = tuple(x for x in r.queries if x[1] not in bad)
            if q:
                out.append(Example(r.person, h, q))
        require(
            all(x[1] not in bad for r in out for x in (*r.history, *r.queries)), "shared source"
        )
        require(
            bool(out) and not owners.intersection(x.person for x in out),
            "empty or contaminated training fold",
        )
        return out

    def raw_fit(self, fit):
        ids, y, m = flatten(fit)
        out = torch.zeros(self.n, 2, dtype=T)
        weights = {}
        if "A" in self.blocks:
            x = self.pair[ids]
            s = torch.cat(
                [
                    (m[:, None] * v.square()).sum().sqrt().clamp_min(1.0e-7).repeat(v.size(1))
                    for v in (x[:, :1], x[:, 1:2], x[:, 2:])
                ]
            )
            weights["A"] = ridge(x / s, y, m) / s
            out[:, 0] = (self.pair @ weights["A"]).clamp(-10, 10)
        if "B" in self.blocks:
            pos = self.pos[ids]
            require((pos >= 0).all(), "nonfit data in utility prior")
            attrs = self.attrs.clone()
            attrs[:, :4] /= math.sqrt(15)
            attrs[:, 4:] /= math.sqrt(6)
            gram = self.train_text[ids[:, None], pos[None, :]].double() + attrs[ids] @ attrs[ids].T
            a = dual_logistic(gram, y, m * len(ids))
            u1 = self.text[ids].T.double() @ a
            u2 = attrs[ids].T @ a
            weights["B"] = (u1, u2)
            out[:, 1] = (self.text @ u1.float() + attrs @ u2).clamp(-10, 10)
        return out, weights

    def view(self, logits, alpha):
        a, b = (logits * alpha).T
        # The stable kernel uses only the length contrast. Without B the
        # same moment solver receives a zero column.
        axis = self.attrs[:, :1].float() if "B" in self.blocks else torch.zeros(self.n, 1)
        return (a + b).clamp(-10, 10).float(), [axis]


def dual_logistic(K, y, w):
    # Accelerated ridge-logistic optimization in the training span.
    root = w.sqrt()
    probe = norm(torch.cos(torch.arange(len(y), dtype=T)))
    for _ in range(15):
        probe = norm(root * (K @ (root * probe)))
    bound = 1.0 + 0.27 * max(0.0, float(probe @ (root * (K @ (root * probe)))))
    a = torch.zeros_like(y)
    scores = a.clone()
    prev, prev_z = a, scores

    def objective(c, z):
        return w @ (F.softplus(z) - y * z) + 0.5 * (c @ z)

    for step in range(120):
        direction = w * (scores.sigmoid() - y) + a
        dz = K @ direction
        sq = direction @ dz
        if sq < 1.0e-13:
            break
        old = objective(a, scores)
        for _ in range(30):
            t, tz = a - direction / bound, scores - dz / bound
            if objective(t, tz) <= old - 0.5 / bound * sq + 1.0e-9:
                break
            bound *= 2
        momentum = step / (step + 3.0)
        a, scores = t + momentum * (t - prev), tz + momentum * (tz - prev_z)
        prev, prev_z = t, tz
    return prev


def source_mass(rows):
    counts = Counter(x[1] for x in rows)
    return torch.tensor([1.0 / counts[x[1]] for x in rows], dtype=T)


def calibrate(scores, fit, fold):
    covariates, outcomes, masses = [], [], []
    for f, s in scores.items():
        subset = [r for r in fit if fold[r.person] == f]
        ids, y, m = flatten(subset)
        covariates.append(s[ids])
        outcomes.append(y)
        masses.append(m * len(subset) / len(fit))
    x, y, w = map(torch.cat, (covariates, outcomes, masses))
    # Positive two-view logit calibration with no orientation-dependent intercept.
    coef = ridge(x, y, w)
    if (coef < 0).any():
        candidates = [torch.zeros(2, dtype=T)]
        for k in range(2):
            v = torch.zeros_like(coef)
            v[k] = ridge(x[:, k : k + 1], y, w).clamp_min(0)[0]
            candidates.append(v)
        coef = min(
            candidates,
            key=lambda b: float(
                w @ F.binary_cross_entropy_with_logits(x @ b, y, reduction="none")
                + 0.005 * b.square().sum()
            ),
        )
    return coef


def moments(fit, views, fold):
    base, axes = next(iter(views.values()))
    dim = len(axes)
    Q = torch.zeros(dim, dim, dtype=T)
    rhs = torch.zeros(dim, dtype=T)
    per = Counter(r.person for r in fit)
    for r in fit:
        base, axes = views[fold[r.person]]
        if not r.history:
            continue
        i = torch.tensor([x[2] for x in r.history])
        j = torch.tensor([x[2] for x in r.queries])
        ph, pq = base[i].double().sigmoid(), base[j].double().sigmoid()
        mh, mq = source_mass(r.history), source_mass(r.queries)
        pair = (mq / mq.sum())[:, None] * (mh / mh.sum())[None, :] / (len(per) * per[r.person])
        x = torch.stack([ax[j] @ ax[i].T for ax in axes], -1).double()
        x = x * (pq * (1 - pq))[:, None, None] * (ph * (1 - ph))[None, :, None]
        # A real held source is also a blind prediction task for the stable memory.
        yy = (torch.tensor([v[3] for v in r.queries]) - pq)[:, None] * (
            torch.tensor([v[3] for v in r.history]) - ph
        )[None, :]
        Q += x.flatten(0, 1).T @ (pair[..., None] * x).flatten(0, 1)
        rhs += x.flatten(0, 1).T @ (pair * yy).flatten()
    Q += torch.eye(dim, dtype=T) * 0.00025
    theta = torch.zeros(dim, dtype=T)
    L = torch.linalg.eigvalsh(Q)[-1]
    for _ in range(180):
        theta = (theta + (rhs - Q @ theta) / L).clamp(0, 1)
    return theta.float()


def crossfit(basis, rows):
    # Each meta-example uses a teacher with the complete outer owner set removed.
    owners = sorted({r.person for r in rows}, key=lambda p: sha256(("530:" + p).encode()).digest())
    fold = {p: k % 4 for k, p in enumerate(owners)}

    def excluded(ex):
        return basis.train_rows(rows, [r for r in rows if fold[r.person] in ex])

    models = {}
    for n in (2, 1, 0):
        for ex in combinations(range(4), n):
            fit = excluded(ex)
            scores, params = basis.raw_fit(fit)
            models[ex] = (scores, params)
    views, meta = {}, {}
    for ex in [(f,) for f in range(4)] + [()]:
        fit = excluded(ex)
        oof = {f: models[tuple(sorted((*ex, f)))][0] for f in {fold[r.person] for r in fit}}
        # Keep per-fold tensors distinct even if the same menu occurs in several folds.
        alpha = calibrate(oof, fit, fold)
        theta = moments(fit, {f: basis.view(t, alpha) for f, t in oof.items()}, fold)
        scores, par = models[ex]
        key = ex[0] if ex else "final"
        b, axes = basis.view(scores, alpha)
        views[key] = (b, axes, theta)
        meta[key] = dict(
            alpha=alpha, theta=theta, nfit=len(fit), params=par, owners=digest_people(fit)
        )
    return fold, views, meta


def digest_people(rows):
    return sha256(repr(sorted(r.person for r in rows)).encode()).hexdigest()


def audit_provenance(fit, fold, basis, meta):
    owners = {}
    for f in range(4):
        leave = [r for r in fit if fold[r.person] == f]
        kept = basis.train_rows(fit, leave)
        require(meta[f]["owners"] == digest_people(kept), "teacher owner hash mismatch")
        # Repeat the purge after flipping every single choice in the receiving fold.
        alt = [
            replace(
                r,
                history=tuple((*v[:3], 1 - v[3], v[4]) for v in r.history),
                queries=tuple((*v[:3], 1 - v[3]) for v in r.queries),
            )
            if fold[r.person] == f
            else r
            for r in fit
        ]
        require(kept == basis.train_rows(alt, leave), "outer choices enter teacher fit")
        for inner in range(4):
            if inner == f:
                continue
            bad = [r for r in fit if fold[r.person] in (f, inner)]
            clean = basis.train_rows(fit, bad)
            require(
                clean == basis.train_rows(alt, bad)
                and not any(fold[r.person] in (f, inner) for r in clean),
                "inner estimator sees outer/inner vote",
            )
        owners[f] = [len(leave), len(kept)]
    return owners


def final_view(basis, population):
    params = population["params"]
    logits = torch.zeros(basis.n, 2, dtype=torch.float64)
    if "A" in params:
        logits[:, 0] = (basis.pair @ params["A"]).clamp(-10, 10)
    if "B" in params:
        u, v = params["B"]
        attrs = basis.attrs.clone()
        attrs[:, :4] /= 15**0.5
        attrs[:, 4:] /= 6**0.5
        logits[:, 1] = (basis.text @ u.float() + attrs @ v).clamp(-10, 10)
    prior, axes = basis.view(logits, population["alpha"])
    require(len(axes) == len(population["theta"]), "Blind kernel ownership drift")
    return {"final": (prior, axes, population["theta"])}


def population_a(basis, meta):
    return {
        key: final_view(
            basis,
            {**m, "params": {name: param for name, param in m["params"].items() if name == "A"}},
        )["final"][0]
        for key, m in meta.items()
    }

"""Source-slot withdrawal, token feedback, and joint PSD update."""

from types import SimpleNamespace as Obj

import torch
import torch.nn.functional as F
from torch import nn

from .bank import Adapt, normalized, q_width
from .bank import query as getquery


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-6)


def decision(b, t):
    return b + 0.5 * torch.tanh(2 * t)


def score(t, head, cols, extra):
    beta, scale = head
    x = cols.clone()
    x[..., 1] = (cols[..., 1] / scale).clamp(-4, 4) * 0.025
    return decision(t.base, (x * beta).sum(-1) + extra)


def solve(t, head, phi, query):
    # R626: K fixed here is its full contextual Gram, r the protected B solve.
    # Inputs [n,history,4,d] and [n,4,d], no operation changes the old kernel.
    X = phi.flatten(2)
    added = X @ X.transpose(1, 2)
    if t.within.all():
        same = t.assign @ t.assign.transpose(1, 2)
        added = added * same
    gram = t.K + added
    M = torch.eye(gram.size(1), device=gram.device, dtype=gram.dtype) + t.D.unsqueeze(-1) * gram
    c = torch.linalg.solve(M, t.r.unsqueeze(-1)).squeeze(-1)
    cols = (c.unsqueeze(-1) * t.k).sum(1)
    add = (phi * query[:, None]).sum((-1, -2))
    z = score(t, head, cols, (c * add).sum(1))
    return z, c, gram, add


def anchor(t, head):
    return score(t, head, t.static, 0.0)


def take(t, ix):
    return Obj(**{k: v[ix] for k, v in vars(t).items()})


def brier_gain(a, b, y):
    p = a.double().sigmoid()
    q = b.double().sigmoid()
    return ((q - p) * (2 * y.double() - q - p)).to(a.dtype)


def slotid(pos, size):
    return ((pos * 2 + 1) * 2 // size).clamp(0, 3)


@torch.no_grad()
def prepare(bank):
    loc = torch.repeat_interleave(torch.arange(len(bank.size), device=bank.device), bank.size)
    pos = torch.arange(len(loc), device=bank.device) - bank.start[loc]
    axis = loc * 4 + slotid(pos, bank.size[loc])
    total = torch.bincount(axis, minlength=4 * len(bank.size))
    means = (
        torch.segment_reduce(bank.tokens.float(), "mean", lengths=total)
        .nan_to_num()
        .view(-1, 4, 64)
    )
    present = total.reshape(-1, 4)[bank.loc].gt(0).all(1)
    a, b = means[bank.loc].unbind(1)
    bank.parts = (a - b) * present[..., None]
    bank.parts = bank.parts / bank.parts.norm(dim=-1, keepdim=True).clamp_min(0.35)
    assert torch.isfinite(bank.parts).all()


def load_start(bank, seed, ckpt, menus):
    torch.manual_seed(seed)
    v = ckpt
    model = Adapt(bank.a).to(bank.device)
    model.load_state_dict(v["state"])
    # The teacher's original coordinates are fixed, including the signs of eigenvectors.
    projection = v["projection"].to(bank.device)
    P = (None, projection, v["scales"].to(bank.device))
    model.requires_grad_(False)
    model.focus = torch.zeros(4, device=bank.device)
    return model, (bank.parts @ unit(P[1].T).T, P[1], P[2])


def read(bank, model, P, menus, hist=None, cred=None, flip=False):
    # Single Q/K/V computation per marker, four attention distributions.
    from torch.utils.checkpoint import checkpoint

    a = bank.a

    def chunk(queries, hint):
        n = len(queries)
        d = a.head_dim
        x = bank.last[queries]
        q, gate = getquery(a, x)
        q = (q.float() + 2 * ((x.float() @ model.qd.T) @ model.qu.T).view_as(q)).to(x)
        q = bank.rotate(normalized(a, "q", q), bank.pos[queries])
        kv = bank.K.shape[1]
        groups = q.shape[1] // kv
        pos = bank.seq[: hint.size(-1)]
        valid = pos < bank.size[queries, None]
        ix = bank.start[queries, None] + pos * valid
        k = bank.K[ix].transpose(1, 2)
        logits = (q.reshape(n, kv, groups, d).float() @ k.float().transpose(-1, -2)) * a.scaling
        grids = slotid(pos, bank.size[queries, None])
        prior = (
            grids[:, None] == torch.arange(4, device=ix.device)[None, :, None]
        ) * 1.3862943611198906
        change = hint * (1 + model.focus.tanh())[None, :, None]
        att = (
            (logits[:, :, :, None] + (prior + change)[:, None, None])
            .masked_fill(~valid[:, None, None, None], -torch.inf)
            .softmax(-1)
        )
        weights = att.flatten(2, 3)
        val = weights @ bank.V[ix].transpose(1, 2).float()
        down = F.linear(bank.X[ix], model.vd.to(x.dtype)).float()
        low = weights @ down[:, None]
        val = val + 2 * torch.einsum("nhgr,hdr->nhgd", low, model.vu.view(kv, d, -1))
        out = val.view(n, kv * groups, 4, d)
        if gate is not None:
            out = out * gate.float().sigmoid()[:, :, None]
        return (out.transpose(1, 2).reshape(n, 4, -1) @ bank.output) @ P[1]

    sizes = bank.size[bank.loc[menus]].amax(1)
    order = sizes.argsort()
    vec = []
    levels = []
    for ix in order.split(48):
        receivers = bank.loc[menus[ix]]
        if flip:
            receivers = receivers.flip(1)
        ids = receivers.flatten()
        L = int(sizes[ix].max())
        hint = bank.parts.new_zeros(len(ids), 4, L)
        if cred is not None:
            valid = bank.seq[:L] < bank.size[ids, None]
            tok = bank.tokens[bank.start[ids, None] + bank.seq[:L] * valid]
            hint = token_change(
                tok,
                valid,
                bank.parts[hist[ix]].repeat_interleave(2, 0),
                cred[ix].repeat_interleave(2, 0),
            )
        if torch.is_grad_enabled() and len(menus) > 96:
            raw = checkpoint(chunk, ids, hint, use_reentrant=False)
        else:
            raw = chunk(ids, hint)
        vec.append(raw[::2] - raw[1::2])
        levels.append(hint.abs().amax((1, 2)).reshape(-1, 2).amax(-1))
    return torch.cat(vec)[order.argsort()], torch.cat(levels)[order.argsort()]


# Match of first-pass local contrasts. Relative position is a prior, not a hard assignment.
def links(old, new):
    sim = (unit(old) @ unit(new).transpose(-1, -2)[:, None]).abs()
    eye = torch.eye(4, device=old.device, dtype=old.dtype)
    a = sim.square() * (1 + 3 * eye)
    return a / torch.maximum(a.sum(-1, True), a.sum(-2, True)).clamp_min(1.0e-8)


def bounded(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1.0)


def geometry(L, P, Q, expose):
    # transport, then require actual directional alignment. R is [n,h,s,d].
    R = P @ Q[:, None]
    corr = (unit(L) * unit(R)).sum(-1).clamp(-1, 1)
    support = (corr.abs() * 4).clamp(max=1.0)
    return L * (0.5 * expose[..., None] * support)[..., None], corr


def transport(left, link, weight):
    return link.transpose(-2, -1) @ (left * weight[..., None])


def resolve(t, h, X, Q):
    z, c, K, k = solve(t, h, X, Q)
    initial = anchor(t, h)
    silent = X.flatten(1).abs().amax(1) == 0
    keep = score(t, h, (t.k * c[..., None]).sum(1), 0.0)
    # Exact zero added evidence: preserve the replay including its tie rule.
    z = torch.where(silent, initial, z)
    return Obj(z=z, c=c, K=K, k=k, old_only=torch.where(silent, initial, keep))


@torch.no_grad()
def withdraw(t, h, L, P, Q):
    n, g = len(t.base), t.assign.size(-1)
    X = P.transpose(-1, -2) @ L
    full = resolve(t, h, X, Q).z
    out = full[:, None, None].expand(n, g, 4).clone()
    active = (t.assign.sum(1) > 0).nonzero()
    for sub in active.split(384):
        i, j = sub.T
        idx = i.repeat_interleave(4)
        target = torch.eye(4, device=L.device, dtype=L.dtype).repeat(len(i), 1)
        mask = 1 - t.assign[i, :, j].repeat_interleave(4, 0)[:, :, None] * target[:, None, :]
        # Mask BEFORE transporting into any target slot; all donor-source rows withdrawn.
        minus = transport(L[idx], P[idx], mask)
        out[i, j] = resolve(take(t, idx), h, minus, Q[idx]).z.view(-1, 4)
    return out, full


def summarize(data, minus, full):
    p = data.proof
    n, _, g = data.t.assign.shape
    delta = full[:, None, None].double().sigmoid() - minus.double().sigmoid()
    gain = brier_gain(minus.double(), full[:, None, None].double(), p.label[:, None, None]).float()
    vals = torch.stack([gain, gain.abs(), delta.square().float()], -1)[p.src, p.g]
    vals = vals * p.mass[:, None, None]
    # Each validation source contributes total mass one, even for a multi-answer menu.
    G, A, D = torch.segment_reduce(vals[p.order], "sum", lengths=p.sizes).unbind(-1)
    mass = torch.segment_reduce(p.mass[p.order], "sum", lengths=p.sizes)[:, None]
    noise = ((mass + 1.0) * (D + D.mean(-1, True))).sqrt()
    # Keep scale separately. Tiny gains are not promoted to full trust by normalization.
    strength = (D / (D + 1.0e-6)).sqrt()
    signed = (G / noise.clamp_min(1.0e-7)).tanh() * strength
    conflict = ((A - G.abs()).clamp_min(0.0) / A.clamp_min(1.0e-7)) * strength
    count = mass / (1.0 + mass) * strength
    v = torch.stack([signed, strength, conflict, count], -1)
    return v.new_zeros(n * g, 4, 4).index_copy(0, p.dest, v).reshape(n, g, 4, 4)


def token_change(token, valid, old, credit):
    # credit[n,history,donor_slot,receiver_slot], shared across physical orders
    sim = torch.einsum("ntd,nhsd->nhst", token.to(old.dtype), old).abs() * 8.0
    # Contract the donor slots before pooling across histories.
    vals = credit.transpose(-1, -2) @ sim
    logit = vals.clamp_min(0).amax(1) - (-vals).clamp_min(0).amax(1)
    return (
        logit - (logit * valid[:, None]).sum(-1, True) / valid.sum(-1)[:, None, None].clamp_min(1)
    ) * valid[:, None]


def features(Q, T, left, raw, z0):
    # Only order-even comparisons; a donor may challenge earlier judgments.
    contribution = raw.c[:, :, None] * ((left * (T @ Q[:, None])).sum(-1) * 0.5)
    local = (unit(left) * unit(T @ Q[:, None])).sum(-1).abs()
    total = contribution.abs().sum((1, 2)).clamp_min(1.0e-8)
    consensus = contribution.sum((1, 2)) / total
    direction = contribution.sign()
    margin = z0.tanh()[:, None, None]
    one = torch.ones_like(direction)
    return torch.stack(
        [
            one,
            local,
            T.sum(-1),
            T.amax(-1),
            direction * margin,
            direction * consensus[:, None, None],
            one * margin.abs(),
            one * consensus[:, None, None].abs(),
        ],
        -1,
    )


class Update(nn.Module):
    def __init__(self, a):
        super().__init__()
        for name, d in [("q", a.q_proj), ("v", a.v_proj)]:
            down = nn.Parameter(torch.empty(4, d.in_features))
            nn.init.kaiming_uniform_(down, a=5**0.5)
            setattr(self, name + "d", down)
            width = q_width(a) if name == "q" else d.out_features
            setattr(self, name + "u", nn.Parameter(torch.zeros(width, 4)))
        self.focus = nn.Parameter(torch.zeros(4))
        # Neutral write .75. Positive and negative trials can strengthen or silence it.
        self.gate = nn.Parameter(
            torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
        )

    def merge(self, warm):
        return Obj(
            focus=self.focus,
            **{
                n: torch.cat([getattr(warm, n), getattr(self, n)], 0 if n.endswith("d") else 1)
                for n in ("qd", "qu", "vd", "vu")
            },
        )


def route(frozen, model, verify):
    E = frozen.E if verify else frozen.E * 0
    s = torch.cat((frozen.F, E), -1) @ model.gate
    return (0.5 + 0.25 * s).clamp(0.0, 1.0) * (frozen.T.sum(-1) > 0)

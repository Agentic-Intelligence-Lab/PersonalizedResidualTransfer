"""Frozen native repeat, trainable final Q/V and full cross-question measurement."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from .data import require
from .encoder import _batch, orthogonal


def q_width(a):
    return a.q_proj.out_features if a.config.model_type == "llama" else a.q_proj.out_features // 2


def normalized(a, name, x):
    return x if a.config.model_type == "llama" else getattr(a, name + "_norm")(x)


def query(a, x):
    if a.config.model_type == "llama":
        return a.q_proj(x).reshape(*x.shape[:-1], -1, a.head_dim), None
    return a.q_proj(x).reshape(*x.shape[:-1], -1, 2 * a.head_dim).chunk(2, -1)


def gated(x, gate):
    return x if gate is None else x * gate.flatten(1).float().sigmoid()


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-7)


def oppose(a, ma, b, mb):
    logits = 8 * (a @ b.transpose(-1, -2)).float()
    v = logits.masked_fill(~mb[:, None], -torch.inf) - mb.sum(1)[:, None, None].log()
    w = F.pad(v, (0, 1)).softmax(-1)[..., :-1]
    return (a.float() - w @ b.float()) * ma[..., None]


def bias(old, mask, new, valid):
    a, b = old.unbind(1)
    ma, mb = mask.unbind(1)
    both = torch.stack([oppose(a, ma, b, mb), oppose(b, mb, a, ma)], 1)
    dot = 8 * (new.flatten(1, 2) @ both.to(new).flatten(1, 2).transpose(1, 2)).float()
    score = dot.view(len(old), 2, new.size(2), 2, old.size(2))
    score = score.masked_fill(~mask[:, None, None], -torch.inf).logsumexp(-1)
    both = score - mask.sum(-1)[:, None, None].log()
    response = F.softplus(both.logsumexp(-1) - math.log(2.0))
    return (response - (response * valid).sum(-1, True) / valid.sum(-1, True)) * valid


class Adapt(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.qd = nn.Parameter(torch.empty(4, a.q_proj.in_features))
        self.vd = nn.Parameter(torch.empty(4, a.v_proj.in_features))
        for t in (self.qd, self.vd):
            nn.init.kaiming_uniform_(t, a=math.sqrt(5))
        self.qu = nn.Parameter(torch.zeros(q_width(a), 4))
        self.vu = nn.Parameter(torch.zeros(a.v_proj.out_features, 4))
        self.W = nn.Parameter(torch.eye(16))


def span(t, sz):
    for i in range(0, len(t), sz):
        yield t[i : i + sz]


@torch.no_grad()
def encode(native, tok, menus):
    """Cache every answer token, plus the marker from which it is read."""
    device = native.body.embed_tokens.weight.device
    dtype = native.body.embed_tokens.weight.dtype
    unique = {}
    loc = torch.tensor(
        [[unique.setdefault((q, s), len(unique)) for s in (a, b)] for q, a, b in menus]
    )
    tokens, offset, count = [], [], []
    end = tok.encode("\n", add_special_tokens=False)
    require(len(end) == 1, "Tokenizer must encode newline as a single token")
    for q, s in unique:
        head = tok.encode("Context\n" + q + "\n\nCandidate\n", add_special_tokens=False)
        tail = tok.encode(s, add_special_tokens=False)
        assert len(tail) > 0
        tokens.append(head + tail + end)
        offset.append(len(head))
        count.append(len(tail))
    assert max(map(len, tokens)) <= native.body.config.max_position_embeddings
    counts = torch.tensor(count)
    n = sum(count)
    w = native.width
    idx = native.start
    assert native.kinds[idx + 3] == "full_attention"
    proj = orthogonal(w, 64).to(device)
    start = counts.cumsum(0) - counts
    pre = torch.empty((n, w), dtype=dtype)
    tokenkeys = torch.empty((n, 64), dtype=dtype)
    marker = torch.empty((len(tokens), w), dtype=dtype)
    mean = marker.clone()
    print("Token counts", len(tokens), n, max(count), w, flush=True)
    done = torch.zeros(len(tokens), dtype=torch.long)
    for b, (ix, ids, length) in enumerate(_batch(tok, tokens, 24, 8192, device)):
        bsz, L = ids.shape
        pos = torch.arange(L, device=device)[None].expand_as(ids)
        emb = native.body.embed_tokens(ids)
        h = native.segment(emb, pos, 0, idx)
        first = native.segment(h, pos, idx, idx + 4)
        second = native.segment(0.5 * (h.float() + first.float()), pos, idx, idx + 3)
        ii = torch.as_tensor(ix, device="cpu")
        heads = torch.tensor(offset)[ii].to(device)
        lengths = counts[ii].to(device)
        assert torch.equal(heads + lengths, length - 1)
        valid = (pos >= heads[:, None]) & (pos < (length - 1)[:, None])
        assert torch.isfinite(second[valid]).all() and torch.isfinite(first[valid]).all()
        linear = (pos - heads[:, None] + start[ii].to(device)[:, None])[valid].cpu()
        pre[linear] = second[valid].cpu()
        tokenkeys[linear] = (
            (torch.nn.functional.normalize(first[valid].float(), dim=-1) @ proj).to(dtype).cpu()
        )
        marker[ii] = second[torch.arange(bsz, device=device), length - 1].cpu()
        mean[ii] = ((first.float() * valid[..., None]).sum(1) / lengths[:, None]).to(dtype).cpu()
        done[ii] += 1

    require(
        bool((done == 1).all()) and torch.isfinite(mean).all() and torch.isfinite(marker).all(),
        "Incomplete token extraction",
    )
    return dict(
        pre=pre,
        marker=marker,
        mean=mean,
        idx=idx,
        loc=loc,
        n=counts,
        start=start,
        offsets=torch.tensor(offset),
        tokenkeys=tokenkeys,
    )


class HostRows:
    """Stage immutable tensors on CPU and move only the requested rows to the model."""

    def __init__(self, shape, dtype):
        self.data = torch.empty(shape, device="cpu", dtype=dtype)
        self.shape = self.data.shape
        self.end = 0

    def __setitem__(self, index, value):
        require(
            index.start == self.end
            and index.stop - index.start == len(value)
            and not value.requires_grad
            and value.dtype == self.data.dtype,
            "Bad cache write",
        )
        self.data[index].copy_(value)
        self.end = index.stop

    def __getitem__(self, index):
        require(self.end == self.shape[0] and index.dtype == torch.long, "Unfinished K/V cache")
        return self.data[index.cpu()].to(index.device)


class Bank:
    @torch.no_grad()
    def __init__(self, native, v, cases, offload=False):
        self.device = native.body.embed_tokens.weight.device
        self.dtype = native.body.embed_tokens.weight.dtype
        assert not any(x.requires_grad for x in native.parameters())
        assert v["idx"] == native.start
        self.n = native
        if native.llama:
            from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as rotary

            self.rope = rotary
        else:
            self.rope = apply_rotary_pos_emb
        self.layer = native.body.layers[native.start + 3]
        self.a = a = self.layer.self_attn
        self.loc = v["loc"].to(self.device)
        self.size = v["n"].to(self.device)
        self.start = v["start"].to(self.device)
        self.max = int(self.size.max())
        self.seq = torch.arange(self.max, device=self.device)
        self.map = orthogonal(native.width, 64).to(self.device).float()
        mean = v["mean"].to(self.device).float() @ self.map
        self.old = mean[self.loc[:, 0]] - mean[self.loc[:, 1]]
        self.tokens = unit(v["tokenkeys"].to(self.device)).to(self.dtype)
        self.last = self.layer.input_layernorm(v["marker"].to(self.device))
        self.pos = (v["offsets"] + v["n"]).to(self.device)
        offset = torch.repeat_interleave(v["offsets"] - v["start"], v["n"]).to(self.device)
        self.X = torch.empty_like(v["pre"], device=self.device)
        w = a.head_dim
        layout = (len(offset), a.k_proj.out_features // w, w)
        if offload:
            self.K = HostRows(layout, self.dtype)
            self.V = HostRows(layout, self.dtype)
        else:
            self.K = torch.empty(layout, device=self.device, dtype=self.dtype)
            self.V = torch.empty_like(self.K)
        for ix in span(torch.arange(len(offset), device=self.device), 8192):
            sl = slice(int(ix[0]), int(ix[-1]) + 1)
            x = self.layer.input_layernorm(v["pre"][sl].to(self.device))
            self.X[sl] = x
            k = a.k_proj(x).view(len(ix), -1, w)
            k = normalized(a, "k", k)
            self.K[sl] = self.rotate(k, offset[sl] + ix)
            self.V[sl] = a.v_proj(x).view(len(ix), -1, w)
        self.output = a.o_proj.weight.float().T @ self.map
        self.rel = self.verify(v)
        # Unconditioned projected output for scale calibration on training menus only.
        neutral = torch.empty_like(mean)
        for ids in span(self.size.argsort(), 128):
            L = int(self.size[ids].max())
            neutral[ids] = self.attention(ids, L, None, None)
        self.neu = neutral[self.loc[:, 0]] - neutral[self.loc[:, 1]]
        links = set()
        for c in cases:
            for i in c.h:
                links.add((i[2], c.q))
                links.update((i[2], j[2]) for j in c.h if j[1] != i[1])
        self.keys = sorted(links)
        self.index = {k: j for j, k in enumerate(self.keys)}
        require(bool(links), "Context training requires at least one cross-source history link")
        self.link = torch.tensor(self.keys, device=self.device)
        lengths = self.size[self.loc].amax(-1)
        sz = lengths[self.link]
        self.length = sz[:, 1]
        self.hint = torch.zeros(len(links), 2, self.max, device=self.device, dtype=self.dtype)
        order = (sz[:, 0].float().log2().ceil() * 16 + sz[:, 1].float().log2().ceil()).argsort()
        for ids in span(order, 64):
            A, B = sz[ids].amax(0).tolist()
            a, m = self.token(self.link[ids, 0], A)
            b, valid = self.token(self.link[ids, 1], B)
            self.hint[ids, :, :B] = bias(a, m, b, valid).to(self.hint)
        assert torch.isfinite(self.hint).all()

    def token(self, idx, L):
        c = self.loc[idx]
        tok = self.seq[:L]
        ok = tok < self.size[c][..., None]
        ix = self.start[c][..., None] + tok * ok
        return self.tokens[ix] * ok[..., None], ok

    def rotate(self, k, pos):
        h = k[None].transpose(1, 2)
        c, s = self.n.body.rotary_emb(
            h, pos[None] if self.n.llama else pos[None, None].expand(3, -1, -1)
        )
        return self.rope(h, h, c, s)[0].transpose(1, 2)[0]

    def attention(self, idx, L, biases, model):
        a = self.a
        d = a.head_dim
        n = len(idx)
        x = self.last[idx]
        q, gate = query(a, x)
        if model is not None:
            q = (q.float() + 2 * ((x.float() @ model.qd.T) @ model.qu.T).view_as(q)).to(x)
        q = self.rotate(normalized(a, "q", q), self.pos[idx])
        kv = self.K.shape[1]
        group = q.shape[1] // kv
        positions = self.seq[:L]
        valid = positions < self.size[idx, None]
        ids = self.start[idx, None] + positions * valid
        k = self.K[ids].transpose(1, 2)
        logits = (q.reshape(n, kv, group, d).float() @ k.float().transpose(-1, -2)) * a.scaling
        if biases is not None:
            logits = logits + biases[:, None, None].float()
        att = logits.masked_fill(~valid[:, None, None], -torch.inf).softmax(-1)
        raw = att @ self.V[ids].transpose(1, 2).float()
        if model is not None:
            down = F.linear(self.X[ids], model.vd.to(x.dtype)).float()
            low = att @ down[:, None]
            raw = raw + 2 * torch.einsum("nhgr,hdr->nhgd", low, model.vu.view(kv, d, 4))
        return gated(raw.reshape(n, -1), gate) @ self.output

    def verify(self, v):
        a = self.a
        d = a.head_dim
        # Independent calculation using native full projections, original positions and SDPA.
        err = []
        for i in [0, int(self.size.argmax()), int(self.size.argmin()), len(self.size) // 2]:
            N = int(self.size[i])
            h = torch.cat([v["pre"][v["start"][i] : v["start"][i] + N], v["marker"][i : i + 1]]).to(
                self.device
            )[None]
            pos = (torch.arange(N + 1, device=self.device) + v["offsets"][i].item())[None]
            x = self.layer.input_layernorm(h)
            q, g = query(a, x)
            k = a.k_proj(x).view(1, N + 1, -1, d)
            k = (normalized(a, "k", k)).transpose(1, 2)
            val = a.v_proj(x).view(1, N + 1, -1, d).transpose(1, 2)
            cs = self.n.body.rotary_emb(h, pos if self.n.llama else pos[None].expand(3, -1, -1))
            q, k = self.rope((normalized(a, "q", q)).transpose(1, 2), k, *cs)
            ratio = q.size(1) // k.size(1)
            ctx = F.scaled_dot_product_attention(
                q[:, :, -1:].float(),
                k[:, :, :-1].repeat_interleave(ratio, 1).float(),
                val[:, :, :-1].repeat_interleave(ratio, 1).float(),
                scale=a.scaling,
            )
            target = (
                gated(ctx.flatten(1), None if g is None else g[:, -1])
                @ a.o_proj.weight.float().T
                @ self.map
            )
            actual = self.attention(torch.tensor([i], device=self.device), N, None, None)
            err.append(float((target - actual).norm() / target.norm().clamp_min(1e-7)))
        assert max(err) < 0.02, err
        return max(err)

    @torch.no_grad()
    def fit_basis(self, ids):
        ids = torch.tensor(sorted(set(ids)), device=self.device)
        a = self.old[ids].double()
        b = self.neu[ids].double()
        require(
            a.square().sum() > 0 and b.square().sum() > 0,
            "No candidate contrast in teacher fit. Check tokenization and fold coverage.",
        )
        metric = a.T @ a / a.square().sum() + b.T @ b / b.square().sum()
        P = torch.linalg.eigh(metric)[1][:, -16:].float()
        da = self.old @ P
        db = self.neu @ P
        scales = torch.stack([t[ids].square().mean().sqrt() for t in (da, db)])
        assert scales.min() > 1e-7
        return da / scales[0], P / scales[1], scales

    def read(self, ids, adapter, projection, neutral=False, flip=False):
        out = []
        left, right, _ = projection
        ordered = self.length[ids].argsort()
        for sub in span(ordered, 96):
            ix = ids[sub]
            L = int(self.length[ix].max())
            receiver = self.loc[self.link[ix, 1]]
            hints = self.hint[ix, :, :L]
            if flip:
                receiver, hints = receiver.flip(1), hints.flip(1)
            if neutral:
                hints = hints * 0
            vec = self.attention(receiver.flatten(), L, hints.flatten(0, 1), adapter) @ right
            out.append(vec[::2] - vec[1::2])
        vec = torch.cat(out)[ordered.argsort()]
        old = left[self.link[ids, 0]]
        score = ((old @ adapter.W) * vec).sum(-1) / 4.0
        return score, vec

"""Frozen four-layer reread and the seed-specific correction head."""

import torch
from torch.nn import functional as F

from prt.data import require


def differences(prefix, mask):
    both = mask.all(-2)
    diff = (prefix[..., 0, :, :] - prefix[..., 1, :, :]) * both[..., None]
    return diff / diff.norm(dim=-1, keepdim=True).clamp_min(0.35)


def ordered_anchors(hidden, route):
    menu, part, chosen = route.unbind(-1)
    return torch.stack((hidden[menu, 1 - chosen, part], hidden[menu, chosen, part]), dim=1)


class NativeEvidence:
    def __init__(self, native, hidden, positions, projected, valid, projection, reader, basis):
        self.native = native
        device = projection.device
        self.hidden = hidden
        self.positions = positions.to(device)
        self.prefix = projected.float().to(device)
        self.mask = valid.to(device) & ~basis.same.to(device)[:, None, None]
        self.projection = projection
        self.context = reader.context
        self.text = basis.text.to(device)
        self.attrs = F.normalize(basis.attrs.float().to(device), dim=-1)

    def read_difference(self, query_ids, route, eligible):
        dim = len(query_ids), 4, self.projection.size(-1)
        values = self.prefix.new_zeros(dim)
        active = eligible.nonzero().flatten()
        if active.numel() == 0:
            return values
        m = query_ids[active]
        chosen = route[active]
        x = self.hidden[m].flatten(0, 1)
        pos = self.positions[m].flatten(0, 1)
        start = self.native.start
        first = self.native.segment(x, pos, start, start + 4)
        focus = F.one_hot(chosen[:, 1], num_classes=4).repeat_interleave(2, 0)[..., None]
        previous = x.float() + (0.5 + 0.2 * focus) * (first.float() - x.float())
        context = ordered_anchors(self.hidden, chosen).repeat_interleave(2, dim=0).float()
        early = pos[:, :1] + torch.tensor([-2, -1], device=pos.device)
        positions = torch.cat((early, pos), dim=1)
        # Both alternatives execute the same layers, token count and positions.
        with_votes = self.native.segment(
            torch.cat((context, previous), 1), positions, start, start + 4
        )[:, 2:]
        neutral = self.native.segment(
            torch.cat((torch.zeros_like(context), previous), 1), positions, start, start + 4
        )[:, 2:]

        def representation(hidden):
            pool = torch.lerp(previous, hidden.float(), 0.5)
            h = F.normalize(F.normalize(pool, dim=-1) @ self.projection, dim=-1)
            paired_shape = (len(m), 2, 4, self.projection.size(-1))
            return differences(h.reshape(paired_shape), self.mask[m])

        values[active] = representation(with_votes) - representation(neutral)
        return values


def predict_scores(stable, feature, beta):
    change = 0.5 * torch.tanh((feature @ beta.T) / 0.5)
    return stable.unsqueeze(-1) + change


def fit_head(stable, x, y, weights, seed):
    scale = x.square().mean(0).sqrt().clamp_min(0.025)
    design = x / scale
    generator = torch.Generator().manual_seed(seed)
    beta = (0.02 * torch.randn(x.size(1), generator=generator)).requires_grad_()
    init = beta.detach().clone()
    optimizer = torch.optim.Adam([beta], lr=0.0125)
    sign = y * 2 - 1
    base_margin = stable * sign
    for _ in range(8):
        for ix in torch.randperm(len(x), generator=generator).split(128):
            score = predict_scores(stable[ix], design[ix], beta.unsqueeze(0)).squeeze(-1)
            ordinary = F.binary_cross_entropy_with_logits(score, y[ix], reduction="none")
            shield = (0.7 * base_margin[ix] - sign[ix] * score).clamp_min(0) * (
                base_margin[ix] > 0.10
            )
            loss = ((ordinary + 0.28 * shield) * weights[ix]).sum() / weights[ix].sum()
            loss = loss + 0.025 * beta.square().sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    require(bool(torch.isfinite(beta).all()), "Nonfinite native residual head")
    return init, (beta.detach() / scale).contiguous()

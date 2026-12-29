"""Unattenuated contextual reader used only as a regression reference."""

import math

import torch
from torch.nn import functional as F

from prt import native
from prt.linear import stable_terms
from prt.transfer import (
    attribute_residual,
    attributes_only,
    contextual_coefficients,
    evidence_quality,
    relation_match,
    source_trials,
)


@torch.no_grad()
def verified_route(e, menus, diffs, mask, signed, confirmed):
    history = diffs[:, :-1]
    match = torch.einsum("bhsd,bsd->bhs", history, diffs[:, -1]).abs()
    sources = (e["assign"] @ confirmed.float()[..., None]).squeeze(-1) > 0
    live = sources[..., None] & mask[:, :-1].all(-2) & mask[:, -1].all(-2)[:, None, :]
    credit = e["assign"] @ signed
    positive = live & (credit > 0) & (match > 0)
    score = (credit * match).masked_fill(~positive, -1.0)
    index = score.flatten(1).argmax(1)
    donor = index[:, None] // match.size(-1)
    part = index % match.size(-1)
    # Internal Bernoulli labels are one for A. Candidate offsets are zero for A.
    chosen = 1 - e["y"].gather(1, donor).squeeze(1).long()
    selected_menu = menus[:, :-1].gather(1, donor).squeeze(1)
    return torch.stack((selected_menu, part, chosen), dim=-1), positive.flatten(1).any(1)


class ReferenceReader(native.NativeEvidence):
    @torch.no_grad()
    def __call__(self, entry, ids, source, days, temporal, stable_axes):
        base, curv, stable = stable_terms(entry["b"], entry["stable"], entry["rho"], entry["y"])
        mask = self.mask[ids]
        spans = native.differences(self.prefix[ids], mask)
        text, attrs = self.text[ids], self.attrs[ids]
        task = (self.context[ids[:, :-1]] * self.context[ids[:, -1:]]).sum(-1).clamp(0, 1)
        task = 0.25 + 0.75 * task
        trials = source_trials(entry.get("purged", entry), source, days, temporal)
        scale = 1 / math.sqrt(3)
        views = [0.5 * scale * spans.transpose(1, 2), scale * text[:, None], scale * attrs[:, None]]
        grams = torch.cat([v @ v.transpose(-1, -2) for v in views], dim=1)
        relevant = torch.cat([relation_match(v.transpose(1, 2), task) for v in views], dim=1)

        def bearing(v):
            units = F.normalize(v, dim=-1)
            return (units[:, :-1] * units[:, -1:]).sum(-1)

        quality, valid = evidence_quality(entry, grams, relevant, trials, bearing(attrs))
        credit = quality[:, :, :4]
        if stable_axes is not None:
            attrs = attribute_residual(attrs, stable_axes.to(attrs))
            attribute_view = scale * attrs[:, None]
            revised_grams = torch.cat(
                (grams[:, :5], attribute_view @ attribute_view.transpose(-1, -2)), dim=1
            )
            new_match = relation_match(attribute_view.transpose(1, 2), task)[:, 0]
            attr_credit = attributes_only(entry, revised_grams, new_match, trials, bearing(attrs))
        else:
            attr_credit = quality[:, :, 5:6]
        route, eligible = verified_route(entry, ids, spans, mask, credit, valid)
        delta = self.read_difference(ids[:, -1], route, eligible)
        fragment_support = ((entry["assign"] @ credit).clamp_min(0) * task[..., None]).sqrt()
        fragments = 0.5 * scale * (spans[:, :-1] * fragment_support[..., None]).flatten(2)

        def history(values, confidence):
            support = ((entry["assign"] @ confidence).clamp_min(0) * task[..., None]).sqrt()
            return scale * values[:, :-1] * support

        text_history = history(text, quality[:, :, 4:5])
        attr_history = history(attrs, attr_credit)
        coef = contextual_coefficients(
            (fragments, text_history, attr_history), curv, stable, entry["covariance"]
        )

        def read(h, query):
            return ((h * query[:, None]).sum(-1) * coef).sum(1)

        scores = torch.stack(
            (
                read(fragments, 0.5 * scale * spans[:, -1].flatten(1)),
                read(fragments, 0.5 * scale * delta.flatten(1)),
                read(text_history, scale * text[:, -1]),
                read(attr_history, scale * attrs[:, -1]),
            ),
            dim=1,
        )
        return base, scores * eligible[:, None], eligible, delta.abs().amax(dim=(1, 2))

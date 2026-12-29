"""Use the same exposure factor for anchor selection and both sides of the history kernel."""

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


class Reader(native.NativeEvidence):
    @torch.no_grad()
    def __call__(self, entry, ids, source, days, temporal, stable_axes, mode="default"):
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
        # The credit was computed before the deployment-specific history reuse.
        gain = entry.get("innovation", torch.ones_like(entry["rho"]))
        # Items sharing a source can have different contexts. Rank anchors by
        # the actual donor-specific support, not a source-wide maximum.
        route, eligible = rank_anchor(entry, ids, spans, mask, credit, valid, gain)
        delta = (
            torch.zeros_like(spans[:, -1])
            if mode == "teacher"
            else self.read_difference(ids[:, -1], route, eligible)
        )
        fragment_support = ((entry["assign"] @ credit).clamp_min(0) * task[..., None]).sqrt()
        fragment_support = fragment_support * gain[..., None]
        fragments = 0.5 * scale * (spans[:, :-1] * fragment_support[..., None]).flatten(2)

        def history(values, confidence):
            support = ((entry["assign"] @ confidence).clamp_min(0) * task[..., None]).sqrt()
            return scale * values[:, :-1] * (support * gain[..., None])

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
        if mode != "default":
            # Terms before coefficient weighting for the joint re-solve.
            raw = (
                torch.stack(
                    (
                        (fragments * (0.5 * scale * spans[:, -1].flatten(1))[:, None]).sum(-1),
                        (fragments * (0.5 * scale * delta.flatten(1))[:, None]).sum(-1),
                        (text_history * (scale * text[:, -1:])).sum(-1),
                        (attr_history * (scale * attrs[:, -1:])).sum(-1),
                    ),
                    dim=-1,
                )
                * eligible[:, None, None]
            )
            values = scores * eligible[:, None]
            torch.testing.assert_close(
                (raw * coef[:, :, None]).sum(1), values, atol=2e-5, rtol=1e-5
            )
            if mode == "teacher":
                return base, values, coef * gain, raw * coef[:, :, None]
            assert mode == "joint"
            gram = sum(v @ v.transpose(1, 2) for v in (fragments, text_history, attr_history))
            return base, values, gain, entry["covariance"].support(gram), curv, stable, raw
        return base, scores * eligible[:, None], eligible, delta.abs().amax(dim=(1, 2))


def rank_anchor(e, menus, diffs, mask, signed, confirmed, gain):
    # Apply the gain after expanding each source back to its observations.
    history = diffs[:, :-1]
    match = torch.einsum("bhsd,bsd->bhs", history, diffs[:, -1]).abs()
    sources = (e["assign"] @ confirmed.float()[..., None]).squeeze(-1) > 0
    live = sources[..., None] & mask[:, :-1].all(-2) & mask[:, -1].all(-2)[:, None, :]
    credit = (e["assign"] @ signed) * gain[..., None]
    positive = live & (credit > 0) & (match > 0)
    index = (credit * match).masked_fill(~positive, -1.0).flatten(1).argmax(1)
    donor = index[:, None] // match.size(-1)
    part = index % match.size(-1)
    choice = 1 - e["y"].gather(1, donor).squeeze(1).long()
    selected = menus[:, :-1].gather(1, donor).squeeze(1)
    return torch.stack((selected, part, choice), dim=1), positive.flatten(1).any(1)

"""Query-independent history statistics and the ownership of covariance."""

from typing import NamedTuple

import torch
import torch.nn.functional as F


class Memory(NamedTuple):
    gradient: torch.Tensor
    curvature: torch.Tensor
    evidence_against: torch.Tensor
    assignment: torch.Tensor

    @classmethod
    def write(cls, history, public, votes, assignment):
        # No query row is accepted by the writer.
        if not (history.shape == public.shape == votes.shape == assignment.shape[:2]):
            raise ValueError("History and source dimensions must agree")
        direction = history - public
        p = history.sigmoid()
        sign = 2 * votes - 1
        against = (F.softplus(-sign * history) - F.softplus(-sign * public)) * (
            public * direction < 0
        )
        return cls(direction * (votes - p), direction.square() * p * (1 - p), against, assignment)

    def estimate(self, mass):
        # The mask in mass excludes each receiver's entire source before aggregation.
        by_source = (mass * self.gradient[:, None]) @ self.assignment
        total = by_source.sum(-1)
        orientation = total.sign()
        largest = (by_source * orientation[..., None]).amax(-1)
        replicated = (total.abs() - largest).relu()
        information = (mass * self.curvature[:, None]).sum(-1)
        change = (replicated / (1 + information)).clamp_max(1) * orientation
        witnesses = (mass * self.evidence_against[:, None]) @ self.assignment
        corroborated = (witnesses.sum(-1) - witnesses.amax(-1).clamp_min(0)).relu()
        return change, -torch.expm1(-corroborated)


def evaluate(cold, public, estimates):
    change, reduction = estimates
    direction = cold - public
    fitted = cold[:, None] + change[..., None] * direction[:, None]
    conflict = (public * direction) < 0
    return (
        fitted
        - reduction[..., None] * (1 + change[..., None]) * direction[:, None] * conflict[:, None]
    )


class Covariance(NamedTuple):
    """Identity of the latent effect shared by observations; no outcome or query."""

    within_source: torch.Tensor | None

    @classmethod
    def from_support(cls, assignment, *, personal):
        if personal:
            return cls(None)  # all sources share one individual utility
        return cls(assignment @ assignment.transpose(-2, -1))

    def support(self, gram):
        if self.within_source is None:
            return gram
        mask = self.within_source
        while mask.dim() < gram.dim():
            mask = mask.unsqueeze(1)
        return gram * mask

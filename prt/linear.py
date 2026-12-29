import torch


def _solve(gram, curvature, target):
    eye = torch.eye(gram.size(-1), dtype=gram.dtype, device=gram.device)
    return torch.linalg.solve(eye + curvature.unsqueeze(-1) * gram, target.unsqueeze(-1)).squeeze(
        -1
    )


@torch.no_grad()
def stable_terms(prior, stable_gram, mass, votes):
    probability = prior[:, :-1].sigmoid()
    curvature = mass * probability * (1 - probability)
    residual = mass * (votes - probability)
    coefficient = _solve(stable_gram[:, :-1, :-1], curvature, residual)
    score = prior[:, -1] + (stable_gram[:, :-1, -1] * coefficient).sum(-1)
    return score, curvature, coefficient

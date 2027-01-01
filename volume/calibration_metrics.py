"""Grouped Bernoulli statistics on variable-size MRI blocks."""

from typing import NamedTuple

import torch


class Blocks(NamedTuple):
    logits: torch.Tensor
    positive: torch.Tensor
    total: torch.Tensor


def native_blocks(logits, counts):
    """Discard the padded plane and retain only 48 voxels per top block."""
    if logits.shape != counts.shape or logits.shape[-1] != 40:
        raise ValueError("Expected matching padded transfer grids")
    total = torch.full_like(counts, 64, dtype=torch.float64)
    total[..., -2:] = torch.tensor([48, 0])
    if counts.dtype != torch.uint8 or (counts > total).any():
        raise ValueError("Invalid native occupancy")
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    return Blocks(*(v[..., :39].flatten().double() for v in (logits, counts, total)))


def log_total(z, positive, total):
    """Stable sum of binary log losses, even at saturated probabilities."""
    return (
        positive * torch.nn.functional.softplus(-z)
        + (total - positive) * torch.nn.functional.softplus(z)
    ).sum()


def scores(blocks):
    z, k, n = blocks
    p = z.sigmoid()
    squared = k * (1 - p).square() + (n - k) * p.square()
    return {
        "brier": float(squared.sum() / n.sum()),
        "log_loss": float(log_total(*blocks) / n.sum()),
        "prevalence": float(k.sum() / n.sum()),
        "mean_probability": float((n * p).sum() / n.sum()),
    }


def histogram(blocks, bins=10):
    """Rows contain exposure, positives, predicted mass and subject support."""
    z, k, n = blocks
    p = z.sigmoid()
    index = (p * bins).long().clamp_max(bins - 1)
    exposure, positive, mass = [
        torch.bincount(index, weights=v, minlength=bins) for v in (n, k, n * p)
    ]
    return torch.stack([exposure, positive, mass, (exposure > 0).double()], dim=1)


def ece(table):
    n, k, m, _ = table.T
    return float((k - m).abs().sum() / n.sum())


def reliability(table):
    """Suppress small contributor cells while preserving the full pooled ECE."""
    curve = []
    for index, (n, k, m, support) in enumerate(table.tolist()):
        if support >= 5:
            curve.append(
                dict(bin=index, voxels=int(n), observed=k / n, predicted=m / n)
            )
    return dict(ece=ece(table), bins=len(table), curve=curve)


def derivatives(blocks, params):
    """Gradient and observed information for slope and intercept."""
    z, k, n = blocks
    p = (params[0] * z + params[1]).sigmoid()
    residual = n * p - k
    weight = n * p * (1 - p)
    grad = torch.stack([residual.dot(z), residual.sum()])
    cross = weight.dot(z)
    hessian = torch.stack([weight.dot(z.square()), cross, cross, weight.sum()]).reshape(
        2, 2
    )
    return grad, hessian

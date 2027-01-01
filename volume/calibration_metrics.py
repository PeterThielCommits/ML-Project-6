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

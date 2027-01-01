"""Paired metrics for aligned phantom stress tests."""

import torch
from torch import Tensor


def cosine(a: Tensor, b: Tensor) -> float | None:
    """Whole-grid cosine, undefined if either importance map is blank."""
    if a.shape != b.shape:
        raise ValueError("Expected aligned maps")
    if any(not torch.isfinite(x).all() or (x < 0).any() for x in (a, b)):
        raise ValueError("Expected finite nonnegative importance")
    u, v = a.double().flatten(), b.double().flatten()
    scale = u.norm() * v.norm()
    return float((u @ v / scale).clip(0, 1)) if scale else None

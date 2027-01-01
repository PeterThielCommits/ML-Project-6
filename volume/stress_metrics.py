"""Paired metrics for aligned phantom stress tests."""

import torch
from torch import Tensor

from .core import scores


def cosine(a: Tensor, b: Tensor) -> float | None:
    """Whole-grid cosine, undefined if either importance map is blank."""
    if a.shape != b.shape:
        raise ValueError("Expected aligned maps")
    if any(not torch.isfinite(x).all() or (x < 0).any() for x in (a, b)):
        raise ValueError("Expected finite nonnegative importance")
    u, v = a.double().flatten(), b.double().flatten()
    scale = u.norm() * v.norm()
    return float((u @ v / scale).clip(0, 1)) if scale else None


def drift(reference: Tensor, changed: Tensor, truth: Tensor, threshold: float) -> dict:
    """Separate threshold crossings, probability drift and accuracy."""
    if not 0 < threshold < 1 or any(
        not ((p >= 0) & (p <= 1)).all() for p in (reference, changed)
    ):
        raise ValueError("Expected probabilities and a decision threshold")
    mask = changed >= threshold
    base = reference >= threshold
    result = scores(mask, truth)
    return {
        **result,
        "mask_dice": scores(mask, base)["dice"],
        "delta_dice": result["dice"] - scores(base, truth)["dice"],
        "mae": float((reference - changed).abs().mean()),
    }

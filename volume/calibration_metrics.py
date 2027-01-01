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

"""Perturbations of normalized phantom tissue and model controls."""

import torch
from torch import Tensor


def noise_pair(x: Tensor, seed: int) -> tuple[Tensor, Tensor]:
    """Reuse one draw so dose comparisons do not mix noise realizations."""
    unit = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    unit *= x != 0
    return x + 0.1 * unit, x + 0.5 * unit

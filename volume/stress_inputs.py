"""Perturbations of normalized phantom tissue and model controls."""

import torch
from torch import Tensor


def noise_pair(x: Tensor, seed: int) -> tuple[Tensor, Tensor]:
    """Reuse one draw so dose comparisons do not mix noise realizations."""
    unit = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    unit *= x != 0
    return x + 0.1 * unit, x + 0.5 * unit


def ramp(x: Tensor) -> Tensor:
    """Vary gain from 0.7 to 1.3 along the last spatial axis."""
    return x * torch.linspace(0.7, 1.3, x.shape[-1], dtype=x.dtype, device=x.device)

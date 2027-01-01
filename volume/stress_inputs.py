"""Perturbations of normalized phantom tissue and model controls."""

import torch
from torch import Tensor

from .core import network


def noise_pair(x: Tensor, seed: int) -> tuple[Tensor, Tensor]:
    """Reuse one draw so dose comparisons do not mix noise realizations."""
    unit = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    unit *= x != 0
    return x + 0.1 * unit, x + 0.5 * unit


def ramp(x: Tensor) -> Tensor:
    """Vary gain from 0.7 to 1.3 along the last spatial axis."""
    return x * torch.linspace(0.7, 1.3, x.shape[-1], dtype=x.dtype, device=x.device)


def orient(x: Tensor, reflected: bool) -> Tensor:
    """Apply or undo a reflection of the first spatial axis."""
    return x.flip(-3) if reflected else x


def conditions(x: Tensor, seed: int):
    mild, severe = noise_pair(x, seed)
    yield "noise_0.1", mild, False
    yield "noise_0.5", severe, False
    yield "gain", ramp(x), False
    yield "reflection", orient(x, True), True


def random_control(width: int, seed: int):
    """Construct one fresh CPU network without changing the caller's CPU RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return network(width).eval()

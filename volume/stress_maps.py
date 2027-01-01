"""Attribution of a common spatial target across model and input changes."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .explain import _capture, _normalize


def freeze_target(logits: Tensor, threshold: float) -> tuple[Tensor, bool]:
    target = logits.detach().sigmoid() >= threshold
    fallback = not target.any()
    if fallback:
        target = torch.zeros_like(
            logits, dtype=torch.bool, memory_format=torch.contiguous_format
        )
        target.view(-1)[logits.argmax()] = True
    return target, fallback


@dataclass(frozen=True)
class Observation:
    probability: Tensor
    saliency: Tensor
    cam: Tensor
    target: Tensor
    fallback: bool


@torch.enable_grad()
def observe(
    model, x: Tensor, threshold: float, target: Tensor | None = None
) -> Observation:
    """Single phantom patch in [1,D,H,W]. A supplied target stays fixed."""
    if model.training or x.ndim != 4 or x.shape[0] != 1:
        raise ValueError("Expected evaluation mode and a single-channel volume")
    patch = x.detach().unsqueeze(0).requires_grad_(True)
    logits, features = _capture(model, patch)
    fallback = False
    if target is None:
        target, fallback = freeze_target(logits, threshold)
    elif target.shape != logits.shape or target.dtype != torch.bool or not target.any():
        raise ValueError("Expected a nonempty binary target matching the logits")
    gx, gf = torch.autograd.grad(logits[target].mean(), (patch, features))
    weighted = features.detach() * gf.mean((2, 3, 4), keepdim=True)
    coarse = weighted.sum(1, keepdim=True).relu()
    cam = F.interpolate(coarse, size=x.shape[1:], mode="trilinear", align_corners=False)
    return Observation(
        logits.detach().sigmoid()[0],
        _normalize(gx.abs())[0],
        _normalize(cam)[0],
        target,
        fallback,
    )

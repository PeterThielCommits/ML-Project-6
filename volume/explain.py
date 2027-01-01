"""Patch-level attribution of a fixed binary segmentation target."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _normalize(values: Tensor) -> Tensor:
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite attribution")
    peak = values.amax()
    return values / peak if peak > 0 else torch.zeros_like(values)


def _capture(model: nn.Module, x: Tensor) -> tuple[Tensor, Tensor]:
    # The last multichannel decoder convolution precedes MONAI's scalar head.
    layers = [
        m for m in model.modules() if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d))
    ]
    if not layers:
        raise ValueError("Grad-CAM requires a 3D convolution")
    layer = next((m for m in reversed(layers) if m.out_channels > 1), layers[-1])
    # InstanceNorm removes per-channel offsets, so pre-normalization
    # gradients sum to zero spatially and cannot weight a Grad-CAM map.
    for block in model.modules():
        if getattr(block, "conv", None) is layer:
            norm = getattr(getattr(block, "adn", None), "N", None)
            if isinstance(norm, nn.InstanceNorm3d):
                layer = norm
                break
    features = []
    handle = layer.register_forward_hook(lambda _m, _args, out: features.append(out))
    try:
        logits = model(x)
    finally:
        handle.remove()
    if len(features) != 1:
        raise ValueError("Grad-CAM layer must run exactly once")
    if logits.shape != x.shape or not torch.isfinite(logits).all():
        raise ValueError("Expected finite single-channel patch logits")
    return logits, features[0]


@torch.no_grad()
def _deletion(
    model: nn.Module,
    x: Tensor,
    target: Tensor,
    baseline: float,
    saliency: Tensor,
    cam: Tensor,
    seed: int,
) -> dict[str, float]:
    eligible = x.flatten().nonzero().flatten()
    count = math.ceil(eligible.numel() * 0.05)
    if not count:
        return dict(
            deleted_voxels=0.0, saliency_drop=0.0, cam_drop=0.0, random_drop=0.0
        )

    # Shuffle once to break ties without favoring the first spatial indices.
    order = torch.randperm(
        eligible.numel(), generator=torch.Generator().manual_seed(seed)
    )
    shuffled = eligible[order.to(x.device)]

    def drop(rank: Tensor | None) -> float:
        chosen = shuffled[:count]
        if rank is not None:
            chosen = shuffled[rank.flatten()[shuffled].topk(count).indices]
        perturbed = x.contiguous().clone()
        perturbed.view(-1)[chosen] = 0
        score = model(perturbed)[target].mean().item()
        if not math.isfinite(score):
            raise ValueError("Non-finite deletion score")
        return baseline - score

    return dict(
        deleted_voxels=float(count),
        saliency_drop=drop(saliency),
        cam_drop=drop(cam),
        random_drop=drop(None),
    )


@torch.inference_mode(False)
@torch.enable_grad()
def explain(
    model: nn.Module,
    x: Tensor,
    seed: int = 0,
    threshold: float = 0.5,
    valid_shape: tuple[int, int, int] | None = None,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """Return normalized absolute input gradients, Grad-CAM and deletion checks."""
    if (
        x.ndim != 5
        or x.shape[:2] != (1, 1)
        or not x.numel()
        or not x.is_floating_point()
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Expected one finite floating-point patch [1,1,D,H,W]")
    if not 0 < threshold < 1:
        raise ValueError("Expected a probability threshold in (0, 1)")
    states = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        patch = x.detach().clone().requires_grad_(True)
        logits, features = _capture(model, patch)
        valid = torch.ones_like(logits, dtype=torch.bool)
        if valid_shape is not None:
            if len(valid_shape) != 3 or any(
                n < 1 or n > m for n, m in zip(valid_shape, x.shape[2:], strict=True)
            ):
                raise ValueError("Invalid unpadded shape")
            valid.zero_()
            valid[(0, 0, *(slice(n) for n in valid_shape))] = True
        target = (logits.detach().sigmoid() >= threshold) & valid
        fallback = not target.any()
        if fallback:
            target = torch.zeros_like(
                logits, memory_format=torch.contiguous_format, dtype=torch.bool
            )
            target.view(-1)[
                logits.detach().masked_fill(~valid, -torch.inf).argmax()
            ] = True
        score = logits[target].mean()
        gx, gf = torch.autograd.grad(score, (patch, features))
        saliency = _normalize(gx.abs() * valid)
        weights = gf.mean(dim=(2, 3, 4), keepdim=True)
        coarse = (weights * features.detach()).sum(dim=1, keepdim=True).relu()
        cam = _normalize(
            F.interpolate(
                coarse, size=x.shape[-3:], mode="trilinear", align_corners=False
            )
            * valid
        )
        checks = _deletion(model, patch, target, score.item(), saliency, cam, seed)
        checks.update(
            fallback=float(fallback), target_voxels=float(target.sum().item())
        )
        return saliency, cam, checks
    finally:
        for module, training in states:
            module.training = training

"""Attribution of a common spatial target across model and input changes."""

import torch
from torch import Tensor


def freeze_target(logits: Tensor, threshold: float) -> tuple[Tensor, bool]:
    target = logits.detach().sigmoid() >= threshold
    fallback = not target.any()
    if fallback:
        target = torch.zeros_like(
            logits, dtype=torch.bool, memory_format=torch.contiguous_format
        )
        target.view(-1)[logits.argmax()] = True
    return target, fallback

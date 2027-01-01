"""Model, fixed-budget training and whole-volume scoring."""

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet
from torch.nn import functional as F


def network(width: int):
    return UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        channels=(width, width * 2, width * 4),
        strides=(2, 2),
        num_res_units=1,
    )


def objective(logits, target, arm):
    if arm not in {"bce", "dice", "combined"}:
        raise ValueError("Unknown loss")
    weight = 12.0 if arm == "combined" else 1.0
    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=logits.new_tensor(weight)
    )
    if arm == "bce":
        return bce
    p = logits.sigmoid()
    overlap = (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return bce + 1 - overlap


def crop(x, y, size, rng):
    padding = [v for n in reversed(x.shape[1:]) for v in (0, max(0, size - n))]
    x, y = F.pad(x, padding), F.pad(y, padding)
    center = None
    if rng.random() < 0.5 and y.any():
        points = y[0].nonzero()
        center = points[rng.randrange(len(points))]
    slices = []
    for axis, n in enumerate(x.shape[1:]):
        start = (
            rng.randint(0, n - size)
            if center is None
            else min(n - size, max(0, int(center[axis]) - size // 2))
        )
        slices.append(slice(start, start + size))
    region = (None, slice(None), *slices)
    return x[region], y[region]


def fit(model, train, arm, steps, size, seed):
    import random

    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    model.train()
    loss_history = []
    for _ in range(steps):
        x, y = crop(*rng.choice(train)(), size, rng)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(x), y, arm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        loss_history.append(loss.item())
    model.eval()
    return loss_history


@torch.inference_mode()
def predict(model, x, size):
    if x.shape[1:] == (size,) * 3:
        logits = model(x[None])
    else:
        logits = sliding_window_inference(
            x[None], (size,) * 3, 1, model, overlap=0.5, mode="gaussian"
        )
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite model output")
    return logits[0].sigmoid()


def scores(mask, target):
    if mask.shape != target.shape:
        raise ValueError("Mask shape mismatch")
    if any(not ((a == 0) | (a == 1)).all() for a in (mask, target)):
        raise ValueError("Overlap metrics require binary masks")
    mask, target = mask.bool(), target.bool()
    tp = int((mask & target).sum())
    fp = int(mask.sum()) - tp
    fn = int(target.sum()) - tp
    union = tp + fp + fn
    return dict(
        dice=2 * tp / (union + tp) if union else 1.0,
        iou=tp / union if union else 1.0,
        tp=tp,
        fp=fp,
        fn=fn,
    )


def paired(delta, seed):
    values = np.asarray(delta)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected one finite difference per paired subject")
    samples = (
        np.random.default_rng(seed).choice(values, (2000, len(values))).mean(axis=1)
    )
    return dict(
        mean=float(values.mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist()
    )


def restore_network(width, state, threshold):
    """Check metadata against saved weights before allocating a U-Net."""
    if type(threshold) not in (int, float) or not 0 < threshold < 1:
        raise ValueError("Expected a probability threshold between zero and one")
    first = (
        state.get("model.0.conv.unit0.conv.weight") if isinstance(state, dict) else None
    )
    if (
        type(width) is not int
        or width < 1
        or not isinstance(first, torch.Tensor)
        or first.shape != (width, 1, 3, 3, 3)
    ):
        raise ValueError("Checkpoint width does not match the encoder")
    if any(
        not isinstance(t, torch.Tensor) or not torch.isfinite(t).all()
        for t in state.values()
    ):
        raise ValueError("Invalid weights")
    model = network(width)
    model.load_state_dict(state)
    return model.eval()

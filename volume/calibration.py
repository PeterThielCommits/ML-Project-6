"""Retrospective probability audit of the seed-17 combined transfer model."""

import torch

from . import calibration_metrics as metrics
from . import transfer
from .sources import REVISIONS


def load_frozen(checkpoint):
    model, meta = transfer.restore(checkpoint)
    if (
        meta.get("arm") != "combined"
        or meta.get("seed") != 17
        or meta.get("sources") != REVISIONS
        or meta.get("epochs") != 2
        or meta.get("width") != 8
    ):
        raise ValueError("Expected seed-17 combined transfer checkpoint")
    return model.eval()


@torch.no_grad()
def stream(model, cache, keys):
    for key in keys:
        x, counts = transfer.read(cache, key)
        yield metrics.native_blocks(model(x), counts)


def fit_validation(model, cache, split):
    validation = set(split["val"])
    if (
        len(validation) != 50
        or len(split["val"]) != 50
        or any(
            validation.intersection(split[s]) for s in ("train", "internal", "external")
        )
    ):
        raise ValueError("Expected 50 independent validation subjects")
    return metrics.fit(stream(model, cache, split["val"]))

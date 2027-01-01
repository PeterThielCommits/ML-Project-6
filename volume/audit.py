"""Local explanations and native-grid inference for a trusted checkpoint."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from .core import predict
from .data import load_image, spatial_unit
from .explain import explain
from .study import restore


def inspect(model, x, size, threshold, seed):
    prob = predict(model, x, size)
    peak = np.unravel_index(int(prob.argmax()), prob.shape[1:])
    start = [
        max(0, min(int(i) - size // 2, n - size))
        for i, n in zip(peak, x.shape[1:], strict=True)
    ]
    region = (0, *(slice(i, i + size) for i in start))
    patch = x[region]
    pad = [v for n in reversed(patch.shape) for v in (0, size - n)]
    sal, cam, checks = explain(
        model, F.pad(patch, pad)[None, None], seed, threshold, valid_shape=patch.shape
    )
    checks["origin"] = start
    maps = {"probability": prob[0], "mask": (prob[0] >= threshold).byte()}
    for name, value in (("saliency", sal), ("gradcam", cam)):
        canvas = torch.zeros_like(x)
        canvas[region] = value[0, 0][tuple(slice(n) for n in patch.shape)]
        maps[name] = canvas[0]
    return maps, checks


def infer(checkpoint: Path, image: Path, out: Path):
    torch.set_num_threads(1)
    model, c, t = restore(checkpoint)
    x, affine = load_image(image)
    maps, checks = inspect(model, x, c["size"], t, c["seed"])
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, values in maps.items():
        result = nib.Nifti1Image(values.numpy(), affine)
        result.header.set_xyzt_units(spatial_unit(image))
        nib.save(result, out / f"{name}.nii.gz")
    (out / "checks.json").write_text(
        json.dumps(
            dict(checks=checks, threshold=t, config=c), indent=2, allow_nan=False
        )
    )


def audit(out, test):
    model, c, t = restore(out / "combined.pt")
    checks = []
    for i, read in enumerate(test):
        x, y = read()
        maps, row = inspect(model, x, c["size"], t, c["seed"] + i)
        checks.append(row)
        if i == 0 and c["snapshot"] == "phantom-v1":
            z = int(y.sum((0, 1, 2)).argmax()) if y.any() else x.shape[-1] // 2
            fig, axes = plt.subplots(1, 5, figsize=(12, 3), layout="constrained")
            for ax, (name, value) in zip(
                axes,
                {
                    "FLAIR": x[0],
                    "Reference": y[0],
                    "Prediction": maps["mask"],
                    "Saliency": maps["saliency"],
                    "Grad-CAM": maps["gradcam"],
                }.items(),
                strict=True,
            ):
                ax.imshow(x[0, :, :, z].T.numpy(), cmap="gray", origin="lower")
                if name != "FLAIR":
                    layer = value[:, :, z].T.numpy()
                    ax.imshow(
                        layer,
                        cmap="inferno",
                        origin="lower",
                        alpha=np.clip(layer * 5, 0, 0.93),
                        vmin=0,
                        vmax=1,
                    )
                ax.set_title(name)
                ax.axis("off")
            fig.suptitle(
                f"Combined loss   /   first test case   /   slice {z}   /   threshold {t:g}"
            )
            fig.savefig(out / "slice.png", dpi=140)
            plt.close(fig)
    (out / "deletion.json").write_text(
        json.dumps(checks, indent=2, allow_nan=False) + "\n"
    )

"""Plot phantom stress summaries and the saved pre-normalization control."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def plot(root):
    current = json.loads((root / "metrics.json").read_text())["summary"]
    previous = json.loads((root / "legacy.json").read_text())["summary"]
    conditions = ["noise_0.1", "noise_0.5", "gain", "reflection", "random_weights"]
    labels = ["Noise σ 0.1", "Noise σ 0.5", "Gain ramp", "Reflection", "Random weights"]
    fig = Figure(figsize=(10, 4.4), layout="constrained")
    left, right = fig.subplots(1, 2, sharey=True)
    y = np.arange(len(labels))
    for ax, title, series in [
        (
            left,
            "Segmentation",
            [
                (current, "dice", "Dice vs truth"),
                (current, "mask_dice", "Dice vs clean mask"),
            ],
        ),
        (
            right,
            "Map cosine vs clean",
            [
                (current, "saliency", "Saliency"),
                (current, "cam", "CAM"),
                (previous, "cam", "Old CAM"),
            ],
        ),
    ]:
        for i, (report, key, name) in enumerate(series):
            values = [report[k][key] for k in conditions]
            ax.scatter(
                values,
                y + (i - (len(series) - 1) / 2) * 0.18,
                s=55,
                label=name,
                marker=["o", "s", "x"][i],
                color=["#225095", "#087968", "#b64921"][i],
            )
        ax.set(yticks=y, yticklabels=labels, xlim=(-0.03, 1.03), ylim=(4.5, -0.5))
        ax.set_title(title, loc="left", weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(
            ncols=len(series),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.09),
            frameon=False,
            fontsize=9,
        )
    fig.suptitle(
        "Fixed-target stability   /   20 synthetic volumes   /   seed 17", weight="bold"
    )
    fig.savefig(root / "stability.png", dpi=155)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)

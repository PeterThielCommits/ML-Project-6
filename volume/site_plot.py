"""Make the two-site comparison using public aggregate statistics only."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root):
    data = json.loads((root / "seed-17.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.23, top=0.74, wspace=0.22)
    fig.text(
        0.035,
        0.89,
        "Whole-lesion overlap on held-out MRI",
        fontsize=16,
        weight="bold",
        color="#16304a",
    )
    fig.text(
        0.035,
        0.045,
        "Mean subject Dice with 95% bootstrap intervals    /    Training seed 17    /    4 mm outputs scored on the 1 mm grid",
        fontsize=9,
        color="#42596e",
    )
    for ax, key, title in zip(
        axes,
        ["internal", "external"],
        ["UCSF  ·  50 scans", "UPenn  ·  147 scans"],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=12, color="#16304a")
        for y, arm, color in zip(
            [2, 1, 0],
            ["intensity", "bce", "combined"],
            ["#667892", "#3569bc", "#007a68"],
            strict=True,
        ):
            row = data[key][arm]
            val = row["dice"]
            low, high = row["dice_ci95"]
            ax.hlines(y, low, high, color=color, lw=2.6)
            ax.scatter(val, y, s=55, color=color, zorder=3)
            ax.text(
                high + 0.014, y, f"{val:.3f}", va="center", color=color, weight="bold"
            )
        ax.set(
            ylim=(-0.55, 2.55),
            xlim=(0.35, 0.88),
            xticks=[0.4, 0.5, 0.6, 0.7, 0.8],
            yticks=[2, 1, 0],
        )
        ax.set_yticklabels(
            ["Intensity", "U-Net · BCE", "U-Net · weighted\nBCE + Dice"]
            if key == "internal"
            else []
        )
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e9ef")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#364c63")
    fig.savefig(root / "sites.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path("results/transfer"))

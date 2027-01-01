"""Compare misses and excess volume at a fixed validation threshold."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root):
    reports = [
        json.loads((root / f"seed-{seed}.json").read_text()) for seed in (17, 23)
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    fig.subplots_adjust(left=0.16, right=0.98, top=0.72, bottom=0.24, wspace=0.16)
    ink = "#193958"
    fig.text(
        0.035, 0.89, "Where volume errors occur", size=17, weight="bold", color=ink
    )
    fig.text(
        0.035,
        0.045,
        "Mean volume per scan (mL)   •   Left: reference tissue missed   /   Right: tissue added outside the reference",
        size=9,
        color=ink,
    )
    for ax, key, title in zip(
        axes,
        ("internal", "external"),
        ("UCSF  /  50 cases", "UPenn  /  147 cases"),
        strict=True,
    ):
        ax.set_title(title, loc="left", color=ink)
        for y, arm, report in [
            (2, "intensity", reports[0]),
            (1, "combined", reports[0]),
            (0, "combined", reports[1]),
        ]:
            for metric, sign, color in (
                ("missed_ml", -1, "#2675a7"),
                ("extra_ml", 1, "#c05937"),
            ):
                value = report[key][metric][arm]
                ax.barh(y, sign * value, height=0.56, color=color)
                ax.text(
                    sign * (value + 1.3),
                    y,
                    f"{value:.1f}",
                    ha="right" if sign < 0 else "left",
                    va="center",
                    fontsize=9,
                    color=ink,
                )
        ax.axvline(0, color=ink, lw=0.8)
        ax.set(
            xticks=[-40, -20, 0, 20, 40],
            xticklabels=[40, 20, 0, 20, 40],
            yticks=[2, 1, 0],
            xlim=(-54, 54),
            ylim=(-0.6, 2.6),
        )
        ax.set_yticklabels(
            ["Intensity", "U-Net · seed 17", "U-Net · seed 23"]
            if key == "internal"
            else []
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=ink)
        ax.grid(axis="x", color="#e7eff4")
        ax.set_axisbelow(True)
    fig.savefig(root / "volumes.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path("results/geometry"))

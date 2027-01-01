"""Render reliability curves from the public aggregate alone."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def plot(report):
    fig = Figure(figsize=(10, 5.3), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, site, label in zip(
        axes,
        ("internal", "external"),
        ("UCSF · internal", "UPenn · external"),
        strict=True,
    ):
        results = report[site]["native"]
        ax.plot([0, 1], [0, 1], color="#707780", ls="--", lw=1.2, label="Ideal")
        for key, title, color, marker in (
            ("raw", "Raw", "#a64117", "o"),
            ("calibrated", "Calibrated", "#006870", "s"),
        ):
            table = results[key]["pooled"]
            ax.plot(
                [r["predicted"] for r in table["curve"]],
                [r["observed"] for r in table["curve"]],
                marker=marker,
                color=color,
                lw=2,
                ms=5,
                label=f"{title}   ECE {table['ece']:.3%}",
            )
        ax.set_title(
            f"{label}   /   n = {results['raw']['subjects']}",
            loc="left",
            fontweight="bold",
        )
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            aspect="equal",
            xlabel="Mean predicted probability",
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(color="#e0e5e8")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    axes[0].set_ylabel("Observed lesion frequency")
    fig.suptitle(
        "Native voxel reliability   /   10 equal-width bins",
        fontsize=15,
        fontweight="bold",
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    fig = plot(json.loads((folder / "aggregate.json").read_text()))
    with (folder / "reliability.png").open("xb") as output:
        fig.savefig(output, dpi=170, format="png")


if __name__ == "__main__":
    main()

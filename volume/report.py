"""Summarize matched phantom studies across distinct training seeds."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core import paired

LABELS = {
    "intensity": "Intensity",
    "bce": "BCE",
    "dice": "BCE + Dice",
    "combined": "Weighted BCE + Dice",
}


def report(paths, out):
    if not paths:
        raise ValueError("Provide at least one study")
    studies = [json.loads((p / "study.json").read_text()) for p in paths]
    settings = [dict(s["config"]) for s in studies]
    seeds = [s.pop("seed") for s in settings]
    if len(set(seeds)) != len(paths) or any(
        s != settings[0] or s["snapshot"] != "phantom-v1" for s in settings
    ):
        raise ValueError("Use matched phantom runs with distinct seeds")
    deletion = []
    for path, study in zip(paths, studies, strict=True):
        n = study["config"]["counts"][2]
        checks = json.loads((path / "deletion.json").read_text())
        if len(checks) != n or any(
            len(study["arms"][arm]["rows"]) != n for arm in LABELS
        ):
            raise ValueError("Incomplete test or deletion records")
        deletion.extend(row for row in checks if not row["fallback"])
    out.mkdir(parents=True, exist_ok=False)
    fig, (ax, curve) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    stats = {}
    cases = {}
    for i, (key, label) in enumerate(LABELS.items()):
        arms = [s["arms"][key] for s in studies]
        cases[key] = np.mean(
            [[row["dice"] for row in arm["rows"]] for arm in arms], axis=0
        )
        values = [arm["summary"]["dice"] for arm in arms]
        stats[key] = {
            metric: float(np.mean([arm["summary"][metric] for arm in arms]))
            for metric in arms[0]["summary"]
        }
        stats[key]["seed_dice"] = values
        stats[key]["thresholds"] = [arm["threshold"] for arm in arms]
        ax.barh(i, np.mean(values), color="#67c4b2")
        ax.scatter(values, [i] * len(values), s=23, color="#162e50")
        if key != "intensity":
            loss = np.array([arm["loss"] for arm in arms])
            curve.plot(np.median(loss, axis=0), label=label, lw=1.5)
    ax.set(
        yticks=range(4),
        yticklabels=LABELS.values(),
        xlim=(0, 1),
        xlabel="Test Dice",
        title="Mean and individual seeds",
    )
    curve.set(
        title="Median training objective",
        xlabel="Update index",
        ylabel="Loss (different scales)",
    )
    curve.legend(frameon=False, fontsize=8)
    for panel in (ax, curve):
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)
    summary = dict(
        seeds=seeds,
        arms=stats,
        combined_minus={
            k: paired(cases["combined"] - v, 17)
            for k, v in cases.items()
            if k != "combined"
        },
        nonempty_predictions=len(deletion),
        mean_drop={
            k: float(np.mean([r[k + "_drop"] for r in deletion]))
            for k in ("saliency", "cam", "random")
        }
        if deletion
        else None,
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    report(**vars(parser.parse_args()))

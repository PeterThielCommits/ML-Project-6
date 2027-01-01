"""Run a fixed-target stress study on phantom-v1 test volumes."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from .core import paired
from .data import phantom
from .stress_inputs import conditions, orient, random_control
from .stress_maps import observe
from .stress_metrics import cosine, drift
from .study import restore


def subject(index, model, control, threshold, seed):
    x, y = phantom(index)
    base = observe(model, x, threshold)
    cases = [("clean", x, False), *conditions(x, seed), ("random_weights", x, False)]
    rows = {}
    for name, image, flip in cases:
        net = control if name == "random_weights" else model
        result = (
            base
            if name == "clean"
            else observe(net, image, threshold, orient(base.target, flip))
        )
        rows[name] = dict(
            **drift(base.probability, orient(result.probability, flip), y, threshold),
            saliency=cosine(base.saliency, orient(result.saliency, flip)),
            cam=cosine(base.cam, orient(result.cam, flip)),
        )
    return dict(
        index=index,
        fallback=base.fallback,
        target=int(base.target.sum()),
        conditions=rows,
    )


def summarize(rows):
    """Preserve undefined similarities and their denominators."""
    groups = {}
    for name in rows[0]["conditions"]:
        cases = [r["conditions"][name] for r in rows]
        positives = [r["dice"] for r in cases if r["tp"] + r["fn"]]
        summary = {
            k: mean(r[k] for r in cases) for k in ("dice", "iou", "mask_dice", "mae")
        }
        summary.update(
            positive_dice=mean(positives) if positives else None,
            empty_n=len(rows) - len(positives),
            empty_fp_cases=sum(not (r["tp"] + r["fn"]) and r["fp"] > 0 for r in cases),
        )
        for key in ("saliency", "cam"):
            values = [r[key] for r in cases if r[key] is not None]
            summary[key] = mean(values) if values else None
            summary[key + "_n"] = len(values)
        summary["dice_change"] = paired([r["delta_dice"] for r in cases], 17)
        groups[name] = summary
    return groups


def contrast(rows, metric, other):
    """Estimate mild noise minus comparator on complete pairs only."""
    values = []
    for row in rows:
        cases = row["conditions"]
        a, b = cases["noise_0.1"][metric], cases[other][metric]
        if a is not None and b is not None:
            values.append(a - b)
    return {"pairs": len(values), "difference": paired(values, 17) if values else None}


def evaluate(checkpoint):
    model, config, threshold = restore(checkpoint)
    if (config.get("snapshot"), config.get("size"), config.get("seed")) != (
        "phantom-v1",
        32,
        17,
    ):
        raise ValueError("Expected seed 17 phantom-v1 checkpoint with patch size 32")
    if config.get("arm") != "combined":
        raise ValueError("Expected a combined-loss phantom checkpoint")
    control = random_control(config["width"], 317)
    rows = [subject(i, model, control, threshold, 17 + i - 40) for i in range(40, 60)]
    return dict(
        threshold=threshold,
        control_seed=317,
        steps=config["steps"],
        width=config["width"],
        torch=str(torch.__version__),
        fallback_cases=sum(row["fallback"] for row in rows),
        summary=summarize(rows),
        mild_minus_severe=contrast(rows, "dice", "noise_0.5"),
        mild_minus_random={
            k: contrast(rows, k, "random_weights") for k in ("saliency", "cam")
        },
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = evaluate(args.checkpoint)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "metrics.json").write_text(payload)


if __name__ == "__main__":
    main()

"""Run a fixed-target stress study on phantom-v1 test volumes."""

from statistics import mean

from .data import phantom
from .stress_inputs import conditions, orient
from .stress_maps import observe
from .stress_metrics import cosine, drift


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
        groups[name] = summary
    return groups

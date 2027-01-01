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
        yield metrics.native_blocks(model(x), counts), x[..., :39].flatten() != 0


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
    return metrics.fit(blocks for blocks, _ in stream(model, cache, split["val"]))


def summarize(rows):
    """Combine equal-person scores and pooled voxel counts separately."""
    table = sum(row["table"] for row in rows)
    return dict(
        subjects=len(rows),
        macro={
            key: sum(r["scores"][key] for r in rows) / len(rows)
            for key in rows[0]["scores"]
        },
        pooled=metrics.reliability(table),
        pooled_ece_sensitivity={
            str(b): metrics.ece(sum(r[str(b)] for r in rows)) for b in (5, 20)
        },
    )


def measure(blocks):
    table = metrics.histogram(blocks)
    return dict(
        scores=dict(**metrics.scores(blocks), ece=metrics.ece(table)),
        table=table,
        **{str(b): metrics.histogram(blocks, b) for b in (5, 20)},
    )


def compare(pairs):
    raw, adjusted = zip(*pairs, strict=True)
    result = {"raw": summarize(raw), "calibrated": summarize(adjusted)}
    result["calibrated_minus_raw"] = {
        key: transfer.paired(
            [b["scores"][key] - a["scores"][key] for a, b in pairs], 17
        )
        for key in ("log_loss", "brier", "ece")
    }
    return result


def evaluate(streamed, params):
    groups = {"native": [], "nonzero_blocks": []}
    for blocks, support in streamed:
        if not support.any():
            raise ValueError("Empty input support")
        restricted = metrics.Blocks(*(field[support] for field in blocks))
        for group, data in zip(groups.values(), (blocks, restricted), strict=True):
            group.append((measure(data), measure(metrics.transform(data, params))))
    return {name: compare(pairs) for name, pairs in groups.items()}


def audit(root, checkpoint):
    transfer.configure()
    split = transfer.verified_split(root)
    cache = root / "blocks"
    model = load_frozen(checkpoint)
    params = fit_validation(model, cache, split)
    report = dict(
        seed=17,
        arm="combined",
        sources=REVISIONS,
        validation_size=len(split["val"]),
        slope=params[0],
        intercept=params[1],
    )
    for site in ("internal", "external"):
        report[site] = evaluate(stream(model, cache, split[site]), params)
    return report


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "checkpoint", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.checkpoint)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.out / "aggregate.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

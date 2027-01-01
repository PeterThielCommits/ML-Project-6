"""Pre-specified UCSF development and UPenn external validation."""

import argparse
import json
import random
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .cohort import GRID, input_volume, prepare, verified_split
from .core import network, objective, paired, restore_network
from .explain import explain
from .sources import REVISIONS

SEED = 17
WIDTH = 8
EPOCHS = 2
METHODS = ("intensity", "bce", "combined")


def configure(seed=SEED):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


def read(cache, key):
    with np.load(cache / f"{key}.npz") as record:
        x = torch.from_numpy(record["x"])[None]
        count = torch.from_numpy(record["counts"])[None]
    return x, count


def native(mask, counts):
    """Score constant block predictions against all original reference voxels."""
    keep = mask[..., :39]
    tp = int((counts[..., :39] * keep).sum())
    total = int(counts.sum())
    pred = int(keep.sum()) * 64 - int(keep[..., -1].sum()) * 16
    union = total + pred - tp
    return dict(
        dice=2 * tp / (total + pred) if union else 1.0,
        iou=tp / union if union else 1.0,
        precision=tp / pred if pred else float(total == 0),
        recall=tp / total if total else float(pred == 0),
        reference_ml=total / 1000,
        predicted_ml=pred / 1000,
    )


@torch.no_grad()
def response(model, x):
    if model is None:
        return x
    logits = model(x)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite output")
    return logits.sigmoid()


def tune(model, cache, keys):
    grid = (
        [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        if model is None
        else [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    )
    scores = []
    for key in keys:
        x, count = read(cache, key)
        p = response(model, x)
        scores.append([native(p >= t, count)["dice"] for t in grid])
    means = np.mean(scores, axis=0)
    return grid[means.argmax()], float(means.max())


def train(cache, split, arm, out, seed=SEED):
    configure(seed)
    tick = time.perf_counter()
    model = network(WIDTH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = random.Random(seed)
    keys = list(split["train"])
    loss_curve = []
    for epoch in range(EPOCHS):
        rng.shuffle(keys)
        losses = []
        for key in keys:
            x, count = read(cache, key)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(x), count.float() / 64, arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5, error_if_nonfinite=True
            )
            optimizer.step()
            losses.append(loss.item())
        loss_curve.append(float(np.mean(losses)))
        print(arm, epoch + 1, loss_curve[-1], flush=True)
    seconds = time.perf_counter() - tick
    threshold, val = tune(model.eval(), cache, split["val"])
    torch.save(
        dict(
            schema="block-v1",
            width=WIDTH,
            state=model.state_dict(),
            arm=arm,
            threshold=threshold,
            validation=val,
            seconds=seconds,
            loss=loss_curve,
            seed=seed,
            epochs=EPOCHS,
            sources=REVISIONS,
        ),
        out / f"{arm}.pt",
    )


def restore(path):
    bundle = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(bundle, dict) or bundle.get("schema") != "block-v1":
        raise ValueError("Expected a transfer checkpoint")
    model = restore_network(bundle["width"], bundle.pop("state"), bundle["threshold"])
    return model, bundle


def summarize(rows):
    dice = np.array([r["dice"] for r in rows])
    summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    summary["dice_ci95"] = paired(dice, SEED)["ci95"]
    summary["median_dice"] = float(np.median(dice))
    summary["below_0.5"] = int((dice < 0.5).sum())
    strata = {}
    for lo, hi in [(0, 50), (50, 100), (100, float("inf"))]:
        group = [r["dice"] for r in rows if lo <= r["reference_ml"] < hi]
        if len(group) >= 5:
            strata[str(lo)] = dict(n=len(group), mean=float(np.mean(group)))
    summary["by_ml"] = strata
    return summary


def evaluate(cache, split, out):
    configure()
    threshold, validation = tune(None, cache, split["val"])
    models = {"intensity": (None, dict(threshold=threshold, validation=validation))}
    for arm in METHODS[1:]:
        models[arm] = restore(out / f"{arm}.pt")
    result = {
        "config": {name: c for name, (_, c) in models.items()},
        "counts": {k: len(v) for k, v in split.items()},
    }
    for site in ("internal", "external"):
        rows = {arm: [] for arm in METHODS}
        checks = []
        for i, key in enumerate(split[site]):
            x, count = read(cache, key)
            for arm, (model, config) in models.items():
                t = config["threshold"]
                start = time.perf_counter()
                mask = response(model, x) >= t
                ms = 1000 * (time.perf_counter() - start)
                rows[arm].append(dict(**native(mask, count), ms=ms))
                if arm == "combined":
                    _, _, check = explain(
                        model, x, seed=SEED + i, threshold=t, valid_shape=(60, 60, 39)
                    )
                    if not check["fallback"]:
                        checks.append(check)
        summary = {arm: summarize(group) for arm, group in rows.items()}
        summary["combined_minus"] = {
            arm: paired(
                [
                    a["dice"] - b["dice"]
                    for a, b in zip(rows["combined"], rows[arm], strict=True)
                ],
                SEED,
            )
            for arm in METHODS[:-1]
        }
        summary["attribution"] = {"nonempty": len(checks)}
        if checks:
            for k in ("saliency_drop", "cam_drop", "random_drop"):
                summary["attribution"][k] = float(np.mean([row[k] for row in checks]))
            for k in ("saliency_drop", "cam_drop"):
                summary["attribution"][k + "_minus_random"] = paired(
                    [r[k] - r["random_drop"] for r in checks], SEED
                )
        result[site] = summary
        print(site, {arm: summary[arm]["dice"] for arm in METHODS}, flush=True)
    (out / "aggregate.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


def expand(blocks):
    full = blocks[0, 0]
    for axis in range(3):
        full = full.repeat_interleave(4, dim=axis)
    return full[: GRID[0], : GRID[1], : GRID[2]].numpy()


def infer(checkpoint, image, out):
    configure()
    model, config = restore(checkpoint)
    x = input_volume(image)[None]
    threshold = config["threshold"]
    p = response(model, x)
    sal, cam, checks = explain(
        model, x, seed=SEED, threshold=threshold, valid_shape=(60, 60, 39)
    )
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, tensor in (
        ("mask", (p >= threshold).byte()),
        ("probability", p),
        ("saliency", sal),
        ("gradcam", cam),
    ):
        scan = nib.Nifti1Image(expand(tensor), nib.load(image).affine)
        scan.header.set_xyzt_units("mm")
        nib.save(scan, out / f"{name}.nii.gz")
    (out / "checks.json").write_text(
        json.dumps(dict(config=config, checks=checks), indent=2, allow_nan=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for cmd in ("prepare", "run", "infer"):
        action = sub.add_parser(cmd)
        if cmd == "run":
            action.add_argument("--seed", type=int, default=SEED)
        if cmd == "infer":
            action.add_argument("checkpoint", type=Path)
            action.add_argument("image", type=Path)
        else:
            action.add_argument("root", type=Path)
        if cmd != "prepare":
            action.add_argument("out", type=Path)
    args = parser.parse_args()
    configure()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "infer":
        infer(args.checkpoint, args.image, args.out)
    else:
        cache = args.root / "blocks"
        split = verified_split(args.root)
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        for arm in METHODS[1:]:
            train(cache, split, arm, args.out, args.seed)
        evaluate(cache, split, args.out)


if __name__ == "__main__":
    main()

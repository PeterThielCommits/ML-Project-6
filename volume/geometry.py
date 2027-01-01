"""Retrospective native-grid audit for the published transfer study."""

import json
from hashlib import sha256

import nibabel as nib
import numpy as np

from .cohort import check_grid


def references(folder):
    """Get expected mask digests from a verified source index."""
    return {
        key: m["lfs"]["sha256"]
        for key, _, m in json.loads((folder / "index.json").read_text())
    }


def reference(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Reference mask checksum mismatch")
    scan = nib.load(path)
    check_grid(scan)
    return np.ascontiguousarray(np.asanyarray(scan.dataobj) > 0)


def score_case(mask, truth, points, count):
    from .boundary import compare
    from .transfer import expand, native

    row = compare(expand(mask), truth, points)
    if row["dice"] != native(mask, count)["dice"]:
        raise ValueError("Native and cached Dice differ")
    return row


def summarize(pairs):
    """Paired complete-case analysis with per-endpoint denominators."""
    from .core import paired

    result = {}
    for key in pairs[0][0]:
        valid = [
            (a[key], b[key])
            for a, b in pairs
            if a[key] is not None and b[key] is not None
        ]
        row = dict(n=len(valid), missing=len(pairs) - len(valid))
        if len(valid) >= 5:
            a, b = np.asarray(valid).T
            row.update(
                intensity=float(a.mean()),
                combined=float(b.mean()),
                combined_minus_intensity=paired(b - a, 17),
            )
        result[key] = row
    return result


def evaluate(root, trial):
    from .boundary import cropped_surface
    from .cohort import verified_split
    from .sources import REVISIONS
    from .transfer import configure, read, response, restore

    configure()
    split = verified_split(root)
    model, cfg = restore(trial / "combined.pt")
    report = json.loads((trial / "aggregate.json").read_text())
    if (
        cfg != report["config"]["combined"]
        or cfg["sources"] != REVISIONS
        or cfg["arm"] != "combined"
    ):
        raise ValueError("Inconsistent trial metadata")
    threshold = report["config"]["intensity"]["threshold"]
    results = {
        "seed": cfg["seed"],
        "intensity_cutoff": threshold,
        "model_cutoff": cfg["threshold"],
    }
    for site, group in zip(REVISIONS, ("internal", "external"), strict=True):
        folder = root / site
        hashes = references(folder)
        rows = []
        for key in split[group]:
            truth = reference(folder / f"{key}_mask.nii.gz", hashes[key])
            points = cropped_surface(truth)
            x, count = read(root / "blocks", key)
            masks = (x >= threshold, response(model, x) >= cfg["threshold"])
            rows.append(tuple(score_case(m, truth, points, count) for m in masks))
        summary = summarize(rows)
        for arm in ("intensity", "combined"):
            if not np.isclose(
                summary["dice"][arm], report[group][arm]["dice"], rtol=0, atol=1e-10
            ):
                raise ValueError("Trial overlap could not be reproduced")
        results[group] = summary
    return results


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.trial), indent=2, allow_nan=False))

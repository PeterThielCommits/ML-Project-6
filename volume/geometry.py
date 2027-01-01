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

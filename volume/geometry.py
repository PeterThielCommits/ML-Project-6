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

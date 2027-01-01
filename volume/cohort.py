"""Compress aligned 1 mm pairs without discarding reference voxel counts."""

import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from .data import load_image
from .sources import COUNTS, REVISIONS, validate_index

GRID = (240, 240, 155)
AFFINE = np.array([[-1, 0, 0, 0], [0, -1, 0, 239], [0, 0, 1, 0], [0, 0, 0, 1]])


def pool(array):
    """Pad superior edge to a multiple of 16, then average 4³ blocks."""
    return F.avg_pool3d(F.pad(array, (0, (-array.shape[-1]) % 16)), 4)


def check_grid(scan):
    if (
        scan.shape != GRID
        or scan.header.get_xyzt_units()[0] != "mm"
        or not np.allclose(scan.affine, AFFINE, atol=1e-4, rtol=0)
    ):
        raise ValueError("Expected aligned 1 mm LPS-space grid")


def input_volume(path):
    check_grid(nib.load(path))
    x, _ = load_image(path)
    return pool(x)


def compress(image, mask, out):
    x = input_volume(image)
    scan = nib.load(mask)
    check_grid(scan)
    labels = scan.get_fdata(dtype=np.float32)
    if not np.isin(labels, [0, 1, 2, 4]).all():
        raise ValueError("Unknown label")
    counts = (pool(torch.from_numpy((labels > 0).astype(np.float32))[None]) * 64).byte()
    np.savez(out, x=x.numpy(), counts=counts.numpy())


def identity(key):
    return hashlib.sha256(key.encode()).hexdigest()


def partition(keys, external):
    ranked = sorted(keys, key=identity)
    if len(set(ranked + external)) != len(ranked) + len(external):
        raise ValueError("Duplicate subject")
    return dict(
        train=ranked[100:],
        val=ranked[50:100],
        internal=ranked[:50],
        external=sorted(external, key=identity),
    )


def prepare(root: Path, *, rebuild=True):
    cache = root / "blocks"
    cache.mkdir(mode=0o700, exist_ok=True)
    keys = []
    seen = set()
    digests = {}
    for site in REVISIONS:
        folder = root / site
        pairs = json.loads((folder / "index.json").read_text())
        if len(pairs) != COUNTS[site]:
            raise ValueError("Incomplete cohort")
        validate_index(site, pairs)
        keys.append([row[0] for row in pairs])
        for key, image, mask in pairs:
            paths = []
            for label, item in (("image", image), ("mask", mask)):
                path = folder / f"{key}_{label}.nii.gz"
                if (
                    hashlib.sha256(path.read_bytes()).hexdigest()
                    != item["lfs"]["sha256"]
                ):
                    raise ValueError("Source changed")
                paths.append(path)
            target = cache / f"{key}.npz"
            if rebuild:
                compress(*paths, target)
            with np.load(target) as data:
                digest = hashlib.sha256(data["x"].tobytes()).digest()
            if digest in seen:
                raise ValueError("Duplicate normalized scan")
            seen.add(digest)
            digests[key] = hashlib.sha256(target.read_bytes()).hexdigest()
    split = partition(*keys)
    (cache / "split.json").write_text(json.dumps(dict(split=split, sha256=digests)))


def verified_split(root):
    keys = []
    for site in REVISIONS:
        pairs = json.loads((root / site / "index.json").read_text())
        validate_index(site, pairs)
        keys.append([row[0] for row in pairs])
    expected = partition(*keys)
    cache = root / "blocks"
    index = json.loads((cache / "split.json").read_text())
    if index["split"] != expected:
        raise ValueError("Unexpected patient split")
    for group in expected.values():
        for key in group:
            if (
                hashlib.sha256((cache / f"{key}.npz").read_bytes()).hexdigest()
                != index["sha256"][key]
            ):
                raise ValueError("Prepared data changed")
    return expected

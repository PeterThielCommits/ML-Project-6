"""Single-channel FLAIR contract shared across training and prediction."""

import csv
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize

import nibabel as nib
import numpy as np
import torch

Pair = tuple[torch.Tensor, torch.Tensor]


def _normalize(array: np.ndarray) -> torch.Tensor:
    support = array != 0
    values = array[support]
    if not values.size or (std := values.std(dtype=np.float64)) == 0:
        raise ValueError("Expected nonconstant nonzero FLAIR tissue")
    normalized = np.zeros_like(array, dtype=np.float32)
    normalized[support] = (values - values.mean(dtype=np.float64)) / std
    return torch.from_numpy(normalized).unsqueeze(0)


def phantom(index: int, size: int = 32) -> Pair:
    """Generate a deterministic synthetic scan with zero background."""
    if size < 16:
        raise ValueError("Expected size >= 16")
    rng = np.random.default_rng(index)
    axis = np.linspace(-1, 1, size, dtype=np.float32)
    x, y, z = np.ix_(axis, axis, axis)
    radius = (x / 0.84) ** 2 + (y / 0.92) ** 2 + (z / 0.80) ** 2
    brain = radius < 1
    signal = 1 + 0.09 * radius + 0.06 * np.sin(14 * x + 5 * z) * np.cos(12 * y)
    signal += rng.normal(0, rng.uniform(0.06, 0.11), brain.shape)
    # Paired central hyperintensities create false positives for intensity rules.
    distractor = ((abs(x) - 0.16) / 0.08) ** 2 + (y / 0.24) ** 2 + (z / 0.09) ** 2 < 1
    signal[distractor] += rng.uniform(0.31, 0.54)
    lesion = np.zeros_like(brain)
    if index % 7:
        cx, cy, cz = rng.uniform(-0.33, 0.33, 3)
        rx, ry, rz = rng.uniform(0.12, 0.26, 3)
        distance = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2
        lesion = brain & (distance <= 1)
        signal += rng.uniform(0.39, 0.65) * lesion + 0.12 * np.exp(-distance)
    return _normalize(signal * brain), torch.from_numpy(lesion.astype(np.float32))[None]


def _read(path: Path) -> tuple[np.ndarray, np.ndarray]:
    scan = nib.load(path)
    if (
        not isinstance(scan, (nib.Nifti1Image, nib.Nifti2Image))
        or len(scan.shape) != 3
        or min(scan.shape) < 1
    ):
        raise ValueError("Expected a 3D NIfTI file")
    affine = scan.affine
    if not np.isfinite(affine).all() or np.linalg.matrix_rank(affine) < 4:
        raise ValueError("Invalid voxel-to-world transform")
    if scan.get_data_dtype().kind not in "uif":
        raise ValueError("Expected real-valued voxels")
    values = scan.get_fdata(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite voxels")
    return values, affine


def spatial_unit(path: Path) -> str:
    return nib.load(path).header.get_xyzt_units()[0]


def load_image(image: Path) -> tuple[torch.Tensor, np.ndarray]:
    """Return normalized FLAIR and its native affine, retaining voxel order."""
    values, affine = _read(image)
    return _normalize(values), affine


def load_pair(image: Path, mask: Path) -> Pair:
    x, affine = load_image(image)
    if spatial_unit(image) != spatial_unit(mask):
        raise ValueError("Spatial units differ")
    labels, label_affine = _read(mask)
    if x.shape[1:] != labels.shape or not np.allclose(
        affine, label_affine, rtol=0, atol=1e-4
    ):
        raise ValueError("Image and mask must share the same voxel grid")
    if not np.isin(labels, [0, 1, 2, 3, 4]).all():
        raise ValueError("Expected binary or BraTS labels")
    return x, torch.from_numpy((labels > 0).astype(np.float32))[None]


def read_manifest(path: Path) -> dict[str, list[tuple[Path, Path]]]:
    """Validate all pairs before fitting. Reject duplicate normalized inputs."""
    groups: dict[str, list[tuple[Path, Path]]] = {"train": [], "val": [], "test": []}
    subjects: set[str] = set()
    files: set[Path] = set()
    scans: set[bytes] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if sorted(rows.fieldnames or []) != ["image", "mask", "split", "subject"]:
            raise ValueError("Expected subject,split,image,mask columns")
        for row in rows:
            if None in row or not all(
                value and value.strip() for value in row.values()
            ):
                raise ValueError("Invalid or missing manifest field")
            subject = normalize("NFKC", row["subject"]).strip().casefold()
            split = row["split"].strip()
            if subject in subjects or split not in groups:
                raise ValueError("Duplicate subject or invalid split")
            image, mask = (
                (path.parent / row[k].strip()).resolve(strict=True)
                for k in ("image", "mask")
            )
            if image == mask or {image, mask} & files:
                raise ValueError("Repeated file path")
            x, _ = load_pair(image, mask)
            digest = sha256(x.numpy().tobytes()).digest()
            if digest in scans:
                raise ValueError("Duplicate scan")
            scans.add(digest)
            files.update((image, mask))
            subjects.add(subject)
            groups[split].append((image, mask))
    if not all(groups.values()):
        raise ValueError("Expected nonempty train, val and test splits")
    return groups

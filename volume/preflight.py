"""Run private, aggregate quality control on a trusted FLAIR manifest."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .data import _normalize, read_manifest


def ambiguous(scan):
    q, qcode = scan.get_qform(coded=True)
    s, scode = scan.get_sform(coded=True)
    if not (qcode or scode):
        return True
    return qcode and scode and not np.allclose(q, s, rtol=0, atol=1e-3)


def near_pairs(groups):
    count = 0
    for left, right in combinations(groups, 2):
        for batch in left.split(256):
            count += int(((batch @ right.T) > 0.995).sum())
    return count


def inspect(path: Path) -> dict:
    """Validate before computing summaries, retaining no partially valid cohort."""
    groups = read_manifest(path)
    flags = Counter()
    counts = {split: len(pairs) for split, pairs in groups.items()}
    volumes = Counter()
    spacings = []
    orientations = set()
    seen_masks = set()
    features = []
    for pairs in groups.values():
        thumbnails = []
        positive = 0
        for image, mask in pairs:
            target = nib.load(mask).get_fdata(dtype=np.float32) > 0
            n = np.count_nonzero(target)
            if any(
                face.any()
                for axis in range(3)
                for face in np.moveaxis(target, axis, 0)[[0, -1]]
            ):
                flags["boundary_contact"] += 1
            if 0 < n < 10:
                flags["tiny_mask"] += 1
            if n > 0.25 * target.size:
                flags["extensive_mask"] += 1
            if n:
                fingerprint = (target.shape, sha256(np.packbits(target)).digest())
                if fingerprint in seen_masks:
                    flags["repeated_mask"] += 1
                seen_masks.add(fingerprint)
                positive += 1
            else:
                flags["empty_mask"] += 1
            scan = nib.load(image)
            raw = scan.get_fdata(dtype=np.float32)
            if np.count_nonzero(raw) < 0.01 * raw.size:
                flags["low_support"] += 1
            normalized = _normalize(raw)
            pooled = torch.nn.functional.adaptive_avg_pool3d(normalized, 8).flatten()
            centered = pooled - pooled.mean()
            if centered.norm() < 1e-8:
                flags["constant_thumbnail"] += 1
            thumbnails.append(torch.nn.functional.normalize(centered, dim=0))
            if normalized.abs().max() > 12:
                flags["signal_outlier"] += 1
            if np.any(target & (raw == 0)):
                flags["label_on_zero"] += 1
            if ambiguous(scan) or ambiguous(nib.load(mask)):
                flags["ambiguous_transform"] += 1
            factor = {"meter": 1000, "mm": 1, "micron": 0.001}.get(
                scan.header.get_xyzt_units()[0]
            )
            if factor is None:
                flags["unknown_units"] += 1
            else:
                spacing = nib.affines.voxel_sizes(scan.affine) * factor
                spacings.append(spacing)
                if n:
                    ml = n * abs(np.linalg.det(scan.affine[:3, :3] * factor)) / 1000
                    volumes[
                        "under_1"
                        if ml < 1
                        else "1_to_under_100"
                        if ml < 100
                        else "100_or_more"
                    ] += 1
            axes = scan.affine[:3, :3]
            lengths = np.linalg.norm(axes, axis=0)
            if lengths.max() > 3 * lengths.min():
                flags["anisotropic"] += 1
            unit_axes = axes / lengths
            if not np.allclose(unit_axes.T @ unit_axes, np.eye(3), atol=1e-3):
                flags["sheared_grid"] += 1
            orientations.add(nib.aff2axcodes(scan.affine))
        features.append(torch.stack(thumbnails))
        if positive == 0:
            flags["partitions_without_lesions"] += 1
    if matches := near_pairs(features):
        flags["similar_cross_split_pairs"] = matches
    if spacings and np.any(np.ptp(spacings, axis=0) > 0.01):
        flags["mixed_spacing"] = 1
    if len(orientations) > 1:
        flags["mixed_orientation"] = 1
    return dict(
        status="review" if flags else "pass",
        counts=counts,
        flags=dict(flags),
        positive_volume_ml=dict(volumes),
    )


# Never interpolate external input or library exceptions into diagnostics.
ACTIONS = {
    "Image and mask must share the same voxel grid": "Check pair registration and shape.",
    "Spatial units differ": "Verify image and mask spatial units.",
    "Duplicate subject or invalid split": "Check subject identity and split names.",
    "Repeated file path": "Check reused paths and aliases.",
    "Duplicate scan": "Audit duplicate scans across all partitions.",
    "Expected binary or BraTS labels": "Verify the label dictionary.",
    "Nonfinite voxels": "Inspect input arrays for NaN or infinity.",
    "Expected nonempty train, val and test splits": "Populate every partition.",
}


def report_for(path: Path) -> dict:
    import contextlib
    import os
    import warnings

    with (
        warnings.catch_warnings(),
        open(os.devnull, "w") as sink,
        contextlib.redirect_stderr(sink),
    ):
        warnings.simplefilter("ignore")
        try:
            return inspect(path)
        except OSError:
            action = "Check file availability, permissions and compression."
        except ValueError as exc:
            action = ACTIONS.get(
                str(exc), "Review CSV columns, NIfTI geometry and voxel values."
            )
        except Exception:
            # The boundary also handles malformed headers and decoder errors.
            action = "Investigate unreadable inputs or internal failure locally."
    return dict(status="blocked", action=action)


def main(argv=None):
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--strict", action="store_true", help="Exit 1 for any review flag"
    )
    args = parser.parse_args(argv)
    report = report_for(args.manifest)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if args.strict and report["status"] == "review":
        return 1
    return 2 if report["status"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Measure two aligned NIfTI masks privately, without running a model."""

import nibabel as nib
import numpy as np


def load_mask(path, *, expert=False):
    """Use explicit units and orthogonal axes so Euclidean distances are physical."""
    image = nib.load(path)
    if (
        not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image))
        or len(image.shape) != 3
    ):
        raise ValueError("Expected a three-dimensional NIfTI mask")
    if image.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Mask spacing must be in millimeters")
    affine = image.affine
    axes = affine[:3, :3]
    spacing = np.linalg.norm(axes, axis=0)
    if (
        not np.isfinite(affine).all()
        or (spacing <= 0).any()
        or not np.allclose(
            (axes / spacing).T @ (axes / spacing), np.eye(3), atol=1e-5, rtol=0
        )
    ):
        raise ValueError("Expected finite orthogonal axes")
    if image.get_data_dtype().kind not in "iuf":
        raise ValueError("Expected real mask values")
    values = np.asarray(image.dataobj)
    if not np.isin(values, [0, 1, 2, 3, 4] if expert else [0, 1]).all():
        raise ValueError("Expected a binary prediction or supported reference labels")
    return values > 0, affine, spacing


def score_masks(prediction, reference):
    from .boundary import distances, surface

    pred, affine, step = load_mask(prediction)
    label, other, _ = load_mask(reference, expert=True)
    if pred.shape != label.shape or not np.allclose(affine, other, rtol=0, atol=1e-4):
        raise ValueError("Prediction and reference must share a grid")
    voxel_ml = float(abs(np.linalg.det(affine[:3, :3])) / 1000)
    total = int(pred.sum() + label.sum())
    hit = int((pred & label).sum())
    return dict(
        dice=2 * hit / total if total else 1.0,
        iou=hit / (total - hit) if total else 1.0,
        predicted_ml=int(pred.sum()) * voxel_ml,
        reference_ml=int(label.sum()) * voxel_ml,
        **distances(surface(pred, step), surface(label, step)),
    )


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    try:
        metrics = score_masks(args.prediction, args.reference)
    except (
        OSError,
        ValueError,
        EOFError,
        nib.filebasedimages.ImageFileError,
        nib.spatialimages.HeaderDataError,
    ):
        parser.error("Check paths, NIfTI integrity, geometry, units and mask labels.")
    print(json.dumps(metrics, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

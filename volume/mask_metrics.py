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

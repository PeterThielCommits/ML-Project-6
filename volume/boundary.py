"""Voxel-center boundary distances on orthogonal grids."""

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree


def surface(mask, spacing=(1.0, 1.0, 1.0)):
    """Foreground voxels adjacent to background across a face, including FOV edges."""
    mask = np.asarray(mask)
    step = np.asarray(spacing, dtype=float)
    if step.shape != (3,) or not np.isfinite(step).all() or (step <= 0).any():
        raise ValueError("Expected three positive finite voxel spacings")
    if mask.ndim != 3 or mask.dtype != bool or not mask.size:
        raise ValueError("Expected a 3D boolean array")
    shell = mask & ~binary_erosion(mask, border_value=0)
    return np.argwhere(shell) * step


def directed(source, target):
    """Nearest surface distance per point without a dense pairwise matrix."""
    if not len(source) or not len(target):
        raise ValueError("Two nonempty surfaces required")
    return cKDTree(target).query(source, k=1)[0]


def distances(predicted, reference):
    """Return undefined distances for missing surfaces, including both empty."""
    tolerances = (1, 2, 4)
    if not len(predicted) or not len(reference):
        return {
            "hd95_mm": None,
            "mean_surface_mm": None,
            **{f"within_{t}mm": None for t in tolerances},
        }
    forward = directed(predicted, reference)
    reverse = directed(reference, predicted)
    agreement = {
        f"within_{t}mm": float(
            ((forward <= t).sum() + (reverse <= t).sum())
            / (len(forward) + len(reverse))
        )
        for t in tolerances
    }
    return dict(
        **agreement,
        hd95_mm=float(max(np.percentile(d, 95) for d in (forward, reverse))),
        mean_surface_mm=float((forward.mean() + reverse.mean()) / 2),
    )


def cropped_surface(mask):
    """Unit grid specialization. Erode only inside the foreground bounding box."""
    if mask.ndim != 3 or mask.dtype != bool or not mask.size:
        raise ValueError("Expected a 3D boolean array")
    bounds = []
    for axes in ((1, 2), (0, 2), (0, 1)):
        occupied = np.flatnonzero(mask.any(axis=axes))
        if not occupied.size:
            return np.empty((0, 3))
        bounds.append(slice(occupied[0], occupied[-1] + 1))
    return surface(mask[tuple(bounds)]) + np.array([s.start for s in bounds])


def compare(mask, truth, reference_points):
    """Score a native 1 mm prediction with a reusable reference surface."""
    if mask.shape != truth.shape or truth.dtype != bool:
        raise ValueError("Expected matching binary volumes")
    points = cropped_surface(mask)
    predicted = int(mask.sum())
    actual = int(truth.sum())
    hit = int((mask & truth).sum())
    return dict(
        dice=2 * hit / (predicted + actual) if predicted + actual else 1.0,
        bias_ml=(predicted - actual) / 1000,
        absolute_error_ml=abs(predicted - actual) / 1000,
        missed_ml=(actual - hit) / 1000,
        extra_ml=(predicted - hit) / 1000,
        **distances(points, reference_points),
    )

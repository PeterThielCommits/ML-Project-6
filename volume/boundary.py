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

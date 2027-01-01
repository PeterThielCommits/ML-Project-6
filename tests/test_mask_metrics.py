import nibabel as nib
import numpy as np
import pytest

from volume.mask_metrics import load_mask


def save(tmp_path, array, affine, unit="mm", name="example.nii"):
    path = tmp_path / name
    image = nib.Nifti1Image(array.astype(np.float32), affine)
    image.header.set_xyzt_units(unit)
    nib.save(image, path)
    return path


def test_mask_geometry_and_roles(tmp_path):
    x = np.zeros((4, 5, 6))
    x[0] = 4
    path = save(tmp_path, x, np.diag([-1, 2, 3, 1]))
    mask, _, spacing = load_mask(path, expert=True)
    assert mask.sum() == 30 and list(spacing) == [1, 2, 3]
    with pytest.raises(ValueError, match="binary"):
        load_mask(path)
    shear = np.eye(4)
    shear[1, 2] = 0.2
    with pytest.raises(ValueError, match="orthogonal"):
        load_mask(save(tmp_path, x, shear))
    with pytest.raises(ValueError, match="millimeters"):
        load_mask(save(tmp_path, x, np.eye(4), "micron"))

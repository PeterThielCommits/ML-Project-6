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


def test_anisotropic_translation_and_misalignment(tmp_path):
    from volume.mask_metrics import score_masks

    grid = np.diag([1, 2, 3, 1])
    a = np.zeros((3, 3, 3))
    a[0, 0, 0] = 1
    pred = save(tmp_path, a, grid)
    truth = save(tmp_path, 4 * np.roll(a, 1, axis=2), grid, name="ref.nii")
    row = score_masks(pred, truth)
    assert row["hd95_mm"] == 3 and row["dice"] == 0
    assert row["reference_ml"] == pytest.approx(0.006)
    grid[0, 3] += 1
    with pytest.raises(ValueError, match="grid"):
        score_masks(pred, save(tmp_path, a, grid, name="other.nii"))


def test_private_cli(tmp_path, monkeypatch, capsys):
    import json

    from volume.mask_metrics import main

    path = tmp_path / "private-case.nii"
    monkeypatch.setattr("sys.argv", ["mask_metrics", str(path), str(path)])
    with pytest.raises(SystemExit):
        main()
    assert "private-case" not in capsys.readouterr().err
    save(tmp_path, np.zeros((3, 3, 3)), np.eye(4), name=path.name)
    main()
    output = json.loads(capsys.readouterr().out)
    assert output["hd95_mm"] is None and output["dice"] == 1

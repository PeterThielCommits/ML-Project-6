from shutil import copyfile

import nibabel as nib
import numpy as np
import pytest
import torch

from volume.data import load_image, load_pair, phantom, read_manifest


def save(path, data, affine=None):
    nib.save(
        nib.Nifti1Image(
            np.asarray(data, dtype=np.float32), np.eye(4) if affine is None else affine
        ),
        path,
    )
    return path


def test_phantom():
    image, mask = phantom(1)
    assert image.shape == mask.shape == (1, 32, 32, 32)
    assert image.dtype == mask.dtype == torch.float32
    assert 0 < mask.mean() < 0.02
    assert torch.equal(image, phantom(1)[0])
    assert not torch.equal(image, phantom(2)[0])
    assert not phantom(7)[1].any()


def test_native_geometry_and_normalization(tmp_path):
    affine = np.diag([-2.0, 1.0, 3.0, 1.0])
    image = save(tmp_path / "image.nii.gz", np.arange(24).reshape(2, 3, 4), affine)
    mask = save(tmp_path / "mask.nii.gz", np.arange(24).reshape(2, 3, 4) % 5, affine)
    x, y = load_pair(image, mask)
    assert x.shape == y.shape == (1, 2, 3, 4)
    assert x.flatten()[0] == 0
    assert abs(x.flatten()[1:].mean()) < 1e-6
    assert torch.isclose(x.flatten()[1:].std(correction=0), torch.tensor(1.0))
    assert y.sum() == 19
    assert np.array_equal(load_image(image)[1], affine)
    save(mask, np.zeros((2, 3, 4)))
    with pytest.raises(ValueError, match="grid"):
        load_pair(image, mask)


@pytest.mark.parametrize(
    "data",
    [
        np.zeros((2, 2, 2)),
        np.ones((2, 2, 2)),
        np.ones((2, 2, 2, 2)),
        np.full((2, 2, 2), np.nan),
    ],
)
def test_reject_invalid_image(tmp_path, data):
    with pytest.raises(ValueError):
        load_image(save(tmp_path / "a.nii", data))


@pytest.fixture
def manifest(tmp_path):
    rng = np.random.default_rng(71)
    rows = ["subject,split,image,mask"]
    for index, split in enumerate(["train", "val", "test"]):
        save(tmp_path / f"x{index}.nii", rng.normal(size=(5, 5, 5)))
        save(tmp_path / f"y{index}.nii", np.zeros((5, 5, 5)))
        rows.append(f"p{index},{split},x{index}.nii,y{index}.nii")
    path = tmp_path / "cases.csv"
    path.write_text("\n".join(rows))
    return path


def test_valid_manifest(manifest):
    assert read_manifest(manifest)["test"] == [
        (manifest.parent / "x2.nii", manifest.parent / "y2.nii")
    ]


@pytest.mark.parametrize(
    ("old", "new"),
    [("p1", "P0"), ("x1", "x0"), ("test", "val"), ("train", "dev"), ("p0", "")],
)
def test_reject_malformed_or_leaking_manifest(manifest, old, new):
    manifest.write_text(manifest.read_text().replace(old, new))
    with pytest.raises(ValueError):
        read_manifest(manifest)


def test_reject_renamed_duplicate(manifest):
    copyfile(manifest.parent / "x0.nii", manifest.parent / "x2.nii")
    with pytest.raises(ValueError, match="Duplicate scan"):
        read_manifest(manifest)


def test_reject_probabilistic_mask(manifest):
    save(manifest.parent / "y1.nii", np.full((5, 5, 5), 0.5))
    with pytest.raises(ValueError, match="labels"):
        read_manifest(manifest)


def test_spatial_units(tmp_path):
    x, y = phantom(2)
    for data, unit in zip([x, y], ["mm", "micron"], strict=True):
        image = nib.Nifti1Image(data[0].numpy(), np.eye(4))
        image.header.set_xyzt_units(unit)
        nib.save(image, tmp_path / f"{unit}.nii")
    with pytest.raises(ValueError, match="units"):
        load_pair(tmp_path / "mm.nii", tmp_path / "micron.nii")


def test_subject_aliases_cannot_cross_splits(tmp_path):
    save(tmp_path / "image.nii", np.arange(8).reshape(2, 2, 2))
    save(tmp_path / "mask.nii", np.ones((2, 2, 2)))
    path = tmp_path / "cases.csv"
    path.write_text(
        "subject,split,image,mask\nA1,train,image.nii,mask.nii\n"
        "Ａ１,val,other.nii,other_mask.nii\n"
    )
    with pytest.raises(ValueError, match="Duplicate subject"):
        read_manifest(path)

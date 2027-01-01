import json

import nibabel as nib
import numpy as np
import pytest
import torch

from volume.audit import audit, infer
from volume.data import phantom
from volume.study import restore, study


def test_pipeline(tmp_path):
    manifest = tmp_path / "subjects.csv"
    lines = ["subject,split,image,mask"]
    affine = np.diag([1.0, 2.0, 3.0, 1.0])
    for i, split in enumerate(["train", "val", "test"], 1):
        x, y = phantom(i, 16)
        for key, array in zip("xy", (x, y), strict=True):
            nib.save(
                nib.Nifti1Image(array[0].numpy(), affine), tmp_path / f"{key}{i}.nii"
            )
        lines.append(f"{i},{split},x{i}.nii,y{i}.nii")
    manifest.write_text("\n".join(lines))
    out = tmp_path / "trial"
    report, test = study(out, manifest, steps=2, size=12, width=4)
    assert report["config"]["counts"] == [1, 1, 1]
    audit(out, test)
    assert not (out / "slice.png").exists()
    dest = tmp_path / "prediction"
    infer(out / "combined.pt", tmp_path / "x3.nii", dest)
    model, c, t = restore(out / "combined.pt")
    assert not model.training and c["size"] == 12
    prob = nib.load(dest / "probability.nii.gz")
    assert np.array_equal(prob.affine, affine)
    assert np.array_equal(
        prob.get_fdata() >= t, nib.load(dest / "mask.nii.gz").get_fdata()
    )
    assert (
        json.loads((out / "deletion.json").read_text())[0]
        == json.loads((dest / "checks.json").read_text())["checks"]
    )
    with pytest.raises(FileExistsError):
        infer(out / "combined.pt", tmp_path / "x3.nii", dest)


def test_invalid(tmp_path):
    with pytest.raises(ValueError):
        study(tmp_path, size=15)
    path = tmp_path / "invalid.pt"
    torch.save({"config": {"schema": 9}}, path)
    with pytest.raises(ValueError):
        restore(path)


def test_checkpoint_formats_are_not_interchangeable(tmp_path):
    from volume.transfer import restore as restore_transfer

    path = tmp_path / "model.pt"
    torch.save({"schema": "block-v1"}, path)
    with pytest.raises(ValueError, match="patch checkpoint"):
        restore(path)
    torch.save({"config": {"schema": 1, "size": 13}}, path)
    with pytest.raises(ValueError, match="transfer checkpoint"):
        restore_transfer(path)
    with pytest.raises(ValueError, match="patch size"):
        restore(path)

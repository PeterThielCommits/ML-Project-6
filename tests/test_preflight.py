import json

import nibabel as nib
import numpy as np
import pytest

from volume.preflight import inspect, main, report_for


def save(path, data, scale=(1, 1, 1), unit="mm"):
    scan = nib.Nifti1Image(data.astype(np.float32), np.diag([*scale, 1]))
    scan.header.set_xyzt_units(unit)
    nib.save(scan, path)


@pytest.fixture
def cohort(tmp_path):
    rng = np.random.default_rng(77)
    rows = ["subject,split,image,mask"]
    for index, split in enumerate(["train", "val", "test"]):
        image = rng.normal(60, 10, (16, 16, 16))
        mask = np.zeros_like(image)
        mask[3 + index : 7 + index, 5:10, 6:10] = 2
        save(tmp_path / f"x{index}.nii", image)
        save(tmp_path / f"y{index}.nii", mask)
        rows.append(f"secret{index},{split},x{index}.nii,y{index}.nii")
    path = tmp_path / "secret.csv"
    path.write_text("\n".join(rows))
    return path


def test_clean_cohort(cohort):
    report = inspect(cohort)
    assert report["status"] == "pass"
    assert report["counts"] == {"train": 1, "val": 1, "test": 1}


def test_duplicate_subject(cohort):
    cohort.write_text(cohort.read_text().replace("secret1", "SECRET0"))
    with pytest.raises(ValueError):
        inspect(cohort)


def test_redacted_missing_scan(cohort):
    (cohort.parent / "x1.nii").unlink()
    report = report_for(cohort)
    assert report["status"] == "blocked"
    assert "x1" not in str(report) and str(cohort.parent) not in str(report)


def test_bad_grid_cli(cohort, capsys):
    save(cohort.parent / "y1.nii", np.zeros((16, 16, 16)), scale=(1, 2, 3))
    assert main([str(cohort)]) == 2
    captured = capsys.readouterr()
    assert not captured.err
    assert "secret" not in captured.out
    assert "registration" in json.loads(captured.out)["action"]


def rescale(cohort, scale, unit="mm"):
    for name in ["x1.nii", "y1.nii"]:
        path = cohort.parent / name
        save(path, nib.load(path).get_fdata(), scale, unit)


def test_orientation(cohort):
    rescale(cohort, (-1, 1, 1))
    assert inspect(cohort)["flags"] == {"mixed_orientation": 1}


def test_spacing(cohort):
    rescale(cohort, (0.001,) * 3, "meter")
    assert not inspect(cohort)["flags"]
    rescale(cohort, (1.2, 1, 1))
    assert inspect(cohort)["flags"]["mixed_spacing"] == 1
    rescale(cohort, (1, 1, 1), "unknown")
    assert inspect(cohort)["flags"]["unknown_units"] == 1


def test_anisotropic(cohort):
    rescale(cohort, (1, 1, 5))
    assert inspect(cohort)["flags"]["anisotropic"] == 1


def test_conflicting_coordinates(cohort):
    path = cohort.parent / "y2.nii"
    scan = nib.Nifti1Image(np.zeros((16, 16, 16)), np.eye(4))
    scan.header.set_xyzt_units("mm")
    scan.set_qform(np.diag([-1, 1, 1, 1]), code=1)
    nib.save(scan, path)
    assert inspect(cohort)["flags"]["ambiguous_transform"] == 1


def test_empty(cohort):
    save(cohort.parent / "y0.nii", np.zeros((16,) * 3))
    assert inspect(cohort)["flags"] == {
        "empty_mask": 1,
        "partitions_without_lesions": 1,
    }


@pytest.mark.parametrize(
    ("count", "flag"), [(1, "tiny_mask"), (2000, "extensive_mask")]
)
def test_extremes(cohort, count, flag):
    mask = np.zeros((16,) * 3)
    mask.flat[:count] = 1
    save(cohort.parent / "y2.nii", mask)
    assert inspect(cohort)["flags"][flag] == 1


@pytest.mark.parametrize("axis", range(3))
def test_boundary(cohort, axis):
    mask = np.zeros((16,) * 3)
    np.moveaxis(mask, axis, 0)[-1, 3, 3] = 1
    save(cohort.parent / "y2.nii", mask)
    assert inspect(cohort)["flags"]["boundary_contact"] == 1


def test_volume_bins(cohort):
    rescale(cohort, (0.003,) * 3, "meter")
    assert inspect(cohort)["positive_volume_ml"] == {"under_1": 2, "1_to_under_100": 1}


def test_background_overlap(cohort):
    path = cohort.parent / "x0.nii"
    image = nib.load(path).get_fdata()
    image[4, 6, 7] = 0
    save(path, image)
    assert inspect(cohort)["flags"]["label_on_zero"] == 1


def test_signal_spike(cohort):
    path = cohort.parent / "x0.nii"
    image = nib.load(path).get_fdata()
    image[4, 6, 7] = 1e6
    save(path, image)
    assert inspect(cohort)["flags"]["signal_outlier"] == 1


def test_approximate_duplicate(cohort):
    image = nib.load(cohort.parent / "x0.nii").get_fdata()
    image[0, 0, 0] += 0.01
    save(cohort.parent / "x2.nii", image)
    assert inspect(cohort)["flags"]["similar_cross_split_pairs"] == 1


def test_duplicate_mask(cohort):
    save(cohort.parent / "y2.nii", nib.load(cohort.parent / "y0.nii").get_fdata())
    assert inspect(cohort)["flags"]["repeated_mask"] == 1


def test_strict(cohort, capsys):
    rescale(cohort, (1, 1, 5))
    assert main([str(cohort)]) == 0
    assert main(["--strict", str(cohort)]) == 1
    assert "secret" not in capsys.readouterr().out


def test_mixed_defects(cohort):
    import subprocess
    import sys
    from pathlib import Path

    rescale(cohort, (1, 1, 5))
    save(cohort.parent / "y0.nii", np.zeros((16,) * 3))
    mask = np.zeros((16,) * 3)
    mask[0, 0, 0] = 1
    save(cohort.parent / "y2.nii", mask)
    proc = subprocess.run(
        [sys.executable, "-m", "volume.preflight", "--strict", str(cohort)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1 and not proc.stderr
    assert "secret" not in proc.stdout
    expected = Path(__file__).resolve().parents[1] / "results/preflight/mixed.json"
    assert json.loads(proc.stdout) == json.loads(expected.read_text())

import pytest

from volume import calibration


def test_wrong_checkpoint(monkeypatch):
    monkeypatch.setattr(
        calibration.transfer, "restore", lambda path: (None, dict(arm="bce", seed=17))
    )
    with pytest.raises(ValueError, match="seed-17"):
        calibration.load_frozen(None)


def test_validation_isolation(monkeypatch):
    split = dict(train=[51], val=list(range(50)), internal=[52], external=[53])
    monkeypatch.setattr(
        calibration, "stream", lambda model, cache, keys: [(key, None) for key in keys]
    )
    monkeypatch.setattr(calibration.metrics, "fit", list)
    assert calibration.fit_validation(None, None, split) == split["val"]
    for site in ("train", "internal", "external"):
        with pytest.raises(ValueError, match="independent"):
            calibration.fit_validation(None, None, {**split, site: [0]})


def test_pooled_and_subject_ece_differ():
    import torch

    z = torch.zeros(1, dtype=torch.double)
    rows = [
        calibration.measure(calibration.metrics.Blocks(z, z + i, z + 1)) for i in (0, 1)
    ]
    summary = calibration.summarize(rows)
    assert summary["pooled"]["ece"] == 0
    assert summary["macro"]["ece"] == 0.5


def test_paired_improvement():
    import torch

    z = torch.zeros(1, dtype=torch.double)
    data = calibration.metrics.Blocks(z, z + 1, z + 4)
    raw = calibration.measure(data)
    calibrated = calibration.measure(data._replace(logits=torch.logit(z + 0.25)))
    result = calibration.compare([(raw, calibrated)] * 5)
    diff = result["calibrated_minus_raw"]["brier"]
    assert diff["ci95"] == pytest.approx([-0.0625, -0.0625])


def test_bins_can_hide_offsetting_errors():
    import torch

    z = torch.tensor([0.05, 0.15], dtype=torch.double).logit()
    blocks = calibration.metrics.Blocks(
        z, torch.tensor([1.0, 1.0]), torch.tensor([10.0, 10.0])
    )
    result = calibration.summarize([calibration.measure(blocks)])
    assert result["pooled_ece_sensitivity"] == pytest.approx({"5": 0.0, "20": 0.05})


def test_support_is_a_sensitivity_analysis():
    import torch

    z = torch.zeros(2, dtype=torch.double)
    data = calibration.metrics.Blocks(z, torch.tensor([0.0, 1.0]), z + 1)
    result = calibration.evaluate([(data, torch.tensor([False, True]))] * 5, [1.0, 0.0])
    assert result["native"]["raw"]["macro"]["prevalence"] == 0.5
    assert result["nonzero_blocks"]["raw"]["macro"]["prevalence"] == 1.0


def test_audit_cli_keeps_subjects_private(tmp_path, monkeypatch):
    import json
    import sys

    import torch

    split = {
        "train": [],
        "val": [f"private-{i}" for i in range(50)],
        "internal": ["private-int"] * 5,
        "external": ["private-ext"] * 5,
    }
    monkeypatch.setattr(calibration.transfer, "verified_split", lambda root: split)
    monkeypatch.setattr(
        calibration, "load_frozen", lambda checkpoint: torch.nn.Identity()
    )
    x = torch.linspace(-2, 2, 40)
    counts = torch.round(x.sigmoid() * 64).byte()
    counts[-2:] = torch.tensor([40, 0])
    monkeypatch.setattr(calibration.transfer, "read", lambda cache, key: (x, counts))
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["audit", ".", "checkpoint", str(out)])
    calibration.main()
    payload = (out / "aggregate.json").read_text()
    assert "private-" not in payload
    assert json.loads(payload)["external"]["native"]["raw"]["subjects"] == 5
    with pytest.raises(FileExistsError):
        calibration.main()

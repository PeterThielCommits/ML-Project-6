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
    monkeypatch.setattr(calibration, "stream", lambda model, cache, keys: keys)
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

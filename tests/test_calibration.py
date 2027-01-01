import pytest

from volume import calibration


def test_wrong_checkpoint(monkeypatch):
    monkeypatch.setattr(
        calibration.transfer, "restore", lambda path: (None, dict(arm="bce", seed=17))
    )
    with pytest.raises(ValueError, match="seed-17"):
        calibration.load_frozen(None)

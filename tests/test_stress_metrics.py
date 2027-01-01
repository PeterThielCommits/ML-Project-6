import pytest
import torch

from volume.stress_metrics import cosine, drift


def test_cosine():
    a = torch.tensor([0.0, 1.0])
    assert cosine(a, a * 3) == 1
    assert cosine(a, a.flip(0)) == 0
    assert cosine(a, a * 0) is None
    for bad in (a[:, None], -a, a + torch.nan):
        with pytest.raises(ValueError):
            cosine(a, bad)


def test_drift_detects_threshold_crossing():
    result = drift(torch.tensor([0.49]), torch.tensor([0.5]), torch.ones(1), 0.5)
    assert result["mask_dice"] == 0
    assert result["delta_dice"] == 1
    assert result["mae"] == pytest.approx(0.01)

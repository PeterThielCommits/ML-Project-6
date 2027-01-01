import pytest
import torch

from volume.stress_metrics import cosine


def test_cosine():
    a = torch.tensor([0.0, 1.0])
    assert cosine(a, a * 3) == 1
    assert cosine(a, a.flip(0)) == 0
    assert cosine(a, a * 0) is None
    for bad in (a[:, None], -a, a + torch.nan):
        with pytest.raises(ValueError):
            cosine(a, bad)

import pytest
import torch

from volume import stress


def test_equivariant_model():
    model = torch.nn.Conv3d(1, 1, 1, bias=False).eval()
    with torch.no_grad():
        model.weight.fill_(1)
    row = stress.subject(42, model, model, 0.5, 17)
    for name in ("clean", "reflection", "random_weights"):
        case = row["conditions"][name]
        assert case["mask_dice"] == 1
        assert case["saliency"] == pytest.approx(1)
        assert case["cam"] == pytest.approx(1)
        assert case["delta_dice"] == 0

import pytest
import torch

from volume import stress_maps as maps
from volume.explain import explain
from volume.stress_inputs import random_control


def test_freeze():
    logits = torch.tensor([-3.0, 1.0, 0.0])
    target, fallback = maps.freeze_target(logits, 0.5)
    assert not fallback and target.tolist() == [False, True, True]
    target, fallback = maps.freeze_target(logits, 0.99)
    assert fallback and target.tolist() == [False, True, False]


def test_fixed_target_changes_gradient_support():
    net = torch.nn.Conv3d(1, 1, 1, bias=False).eval()
    net.weight.data.fill_(1.0)
    x = torch.ones(1, 2, 2, 2)
    target = torch.zeros_like(x[None], dtype=torch.bool)
    target.flatten()[1] = True
    row = maps.observe(net, x, 0.5, target)
    assert torch.equal(row.saliency.bool(), target[0])
    assert net.weight.grad is None
    with pytest.raises(ValueError, match="nonempty"):
        maps.observe(net, x, 0.5, target & False)


@pytest.mark.parametrize("threshold", [0.25, 0.9999999])
def test_clean_explanation_parity(threshold):
    model = random_control(2, 17)
    x = torch.linspace(-1, 1, 8**3).reshape(1, 8, 8, 8)
    obs = maps.observe(model, x, threshold)
    saliency, cam, checks = explain(model, x[None], threshold=threshold)
    assert obs.fallback == checks["fallback"]
    assert obs.target.sum() == checks["target_voxels"]
    torch.testing.assert_close(obs.cam, cam[0])
    torch.testing.assert_close(obs.saliency, saliency[0])

import pytest
import torch
from monai.networks.nets import UNet
from torch import nn

from volume.explain import _capture, explain


def point_model():
    model = nn.Conv3d(1, 1, 1)
    nn.init.ones_(model.weight)
    nn.init.constant_(model.bias, -2)
    return model


def test_fixed_target_and_equal_budget():
    model = point_model()
    x = torch.ones(1, 1, 4, 4, 4)
    x[..., 1, 1, 2] = 5
    sal, cam, checks = explain(model, x)
    assert torch.equal(sal, (x == 5).float())
    assert torch.equal(cam, sal)
    assert checks == dict(
        deleted_voxels=4.0,
        target_voxels=1.0,
        fallback=0.0,
        saliency_drop=5.0,
        cam_drop=5.0,
        random_drop=0.0,
    )
    assert model.training
    assert model.weight.grad is None


def test_empty_case():
    x = torch.zeros(1, 1, 4, 4, 4)
    sal, cam, checks = explain(point_model(), x)
    assert checks["fallback"] == checks["target_voxels"] == 1
    assert checks["deleted_voxels"] == checks["cam_drop"] == 0
    assert sal.sum() == 1
    assert not cam.any()


def test_monai_replay():
    model = UNet(3, 1, 1, (2, 4, 8), (2, 2), num_res_units=1)
    model.model[0].eval()
    with torch.inference_mode():
        x = torch.randn(1, 1, 12, 12, 12)
        state = torch.get_rng_state()
        a, b, checks = explain(model, x)
        assert torch.equal(state, torch.get_rng_state())
        assert checks == explain(model, x)[2]
    for t in (a, b):
        assert t.shape == x.shape and not t.requires_grad
        assert 0 <= t.min() <= t.max() <= 1
    assert model.training and not model.model[0].training
    assert all(not m._forward_hooks for m in model.modules())


def test_cleanup_on_error():
    model = nn.Sequential(point_model(), nn.Flatten(1))
    with pytest.raises(ValueError, match="logits"):
        explain(model, torch.ones(1, 1, 2, 2, 2))
    assert model.training and not model[0]._forward_hooks
    with pytest.raises(ValueError, match="patch"):
        explain(model, torch.ones(2, 1, 2, 2, 2))


def test_padding_cannot_be_target():
    x = torch.zeros(1, 1, 4, 4, 4)
    x[:, :, :2] = -1
    sal, _, row = explain(point_model(), x, valid_shape=(2, 4, 4))
    assert row["fallback"] == 1
    assert sal[:, :, :2].sum() == 1


def test_decoder_cam_uses_normalized_features():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(17)
        model = UNet(3, 1, 1, (2, 4, 8), (2, 2), num_res_units=1).eval()
        x = torch.randn(1, 1, 12, 12, 12)
    logits, features = _capture(model, x)
    torch.testing.assert_close(
        features.mean((2, 3, 4)), torch.zeros(1, 2), atol=1e-5, rtol=0
    )
    (gradient,) = torch.autograd.grad(logits.max(), features)
    assert gradient.mean((2, 3, 4)).abs().max() > 1e-6

import random

import pytest
import torch

from volume.core import crop, network, objective, paired, predict, scores


def test_counts():
    x = torch.tensor([1, 0, 1])
    y = torch.tensor([0, 1, 1])
    assert scores(x, y) == dict(dice=0.5, iou=1 / 3, tp=1, fp=1, fn=1)
    assert scores(x * 0, y * 0)["dice"] == 1
    assert scores(x, y * 0)["iou"] == 0
    with pytest.raises(ValueError):
        scores(x, y[:1])
    assert paired([0.5] * 3, 3)["ci95"] == [0.5, 0.5]


@pytest.mark.parametrize("arm", ["bce", "dice", "combined"])
def test_empty_backward(arm):
    x = torch.zeros(1, 1, 8, 8, 8, requires_grad=True)
    objective(x, torch.zeros_like(x), arm).backward()
    assert (x.grad > 0).all()


def test_windows():
    torch.set_num_threads(1)
    x = torch.randn(1, 9, 11, 6)
    a, b = crop(x, x, 8, random.Random(1))
    assert a.shape == (1, 1, 8, 8, 8) and torch.equal(a, b)
    assert torch.allclose(
        predict(torch.nn.LeakyReLU(1.0), x, 8), x.sigmoid(), atol=1e-6
    )
    assert predict(network(4).eval(), x, 8).shape == x.shape


@pytest.mark.parametrize("delta", [[], [[1, 2]], [float("nan")], [float("inf")]])
def test_invalid_bootstrap_inputs(delta):
    with pytest.raises(ValueError, match="paired"):
        paired(delta, 17)


@pytest.mark.parametrize("value", [0.7, -1, 2, float("nan")])
def test_scores_require_discrete_masks(value):
    bad = torch.tensor([value])
    good = torch.zeros_like(bad)
    for pair in ((bad, good), (good, bad)):
        with pytest.raises(ValueError, match="binary"):
            scores(*pair)


def test_checkpoint_metadata_and_weights():
    from volume.core import restore_network

    state = network(4).state_dict()
    for cutoff in (0, 1, float("nan"), "0.5"):
        with pytest.raises(ValueError, match="threshold"):
            restore_network(4, state, cutoff)
    with pytest.raises(ValueError, match="width"):
        restore_network(1000000, state, 0.5)
    next(iter(state.values())).fill_(float("inf"))
    with pytest.raises(ValueError, match="weights"):
        restore_network(4, state, 0.5)

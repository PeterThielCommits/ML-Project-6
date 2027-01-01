import torch

from volume import stress_maps as maps


def test_freeze():
    logits = torch.tensor([-3.0, 1.0, 0.0])
    target, fallback = maps.freeze_target(logits, 0.5)
    assert not fallback and target.tolist() == [False, True, True]
    target, fallback = maps.freeze_target(logits, 0.99)
    assert fallback and target.tolist() == [False, True, False]

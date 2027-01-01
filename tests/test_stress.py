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


def test_undefined_cam_and_empty_masks():
    model = torch.nn.Conv3d(1, 1, 1, bias=False).eval()
    with torch.no_grad():
        model.weight.zero_()
    cases = [stress.subject(i, model, model, 0.9, i) for i in (40, 42)]
    assert all(row["fallback"] for row in cases)
    summary = stress.summarize(cases)["clean"]
    assert summary["cam"] is None and summary["cam_n"] == 0
    assert summary["empty_n"] == 1 and summary["empty_fp_cases"] == 0
    assert summary["dice"] == 0.5 and summary["positive_dice"] == 0


def test_complete_pairs():
    rows = [
        {"conditions": {"noise_0.1": {"cam": a}, "other": {"cam": b}}}
        for a, b in ((0.75, 0.25), (0.9, None), (None, 0.6))
    ]
    stats = stress.contrast(rows, "cam", "other")
    assert stats["pairs"] == 1
    assert stats["difference"]["ci95"] == [0.5, 0.5]


def test_exclude_other_data(monkeypatch):
    monkeypatch.setattr(
        stress, "restore", lambda path: (None, {"snapshot": "private"}, 0.5)
    )
    with pytest.raises(ValueError, match="phantom"):
        stress.evaluate(None)

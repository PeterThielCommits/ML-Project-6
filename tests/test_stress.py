import json
from pathlib import Path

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


def test_stress_matches_original_study():
    root = Path(__file__).resolve().parents[1] / "results"
    study = json.loads((root / "seed-17/study.json").read_text())["arms"]["combined"]
    current = json.loads((root / "stress/metrics.json").read_text())
    old = json.loads((root / "stress/legacy.json").read_text())
    assert current["threshold"] == old["threshold"] == study["threshold"]
    for index, (row, previous, original) in enumerate(
        zip(current["rows"], old["rows"], study["rows"], strict=True), 40
    ):
        assert index == row["index"] == previous["index"]
        assert row["conditions"]["clean"]["dice"] == original["dice"]
        assert row["conditions"]["noise_0.5"]["dice"] == original["noisy_dice"]
        for key, case in row["conditions"].items():
            baseline = previous["conditions"][key]
            assert all(v == baseline[k] for k, v in case.items() if k != "cam")
    assert current["summary"] == stress.summarize(current["rows"])


def test_stress_rejects_wrong_objective(tmp_path):
    from volume.core import network

    path = tmp_path / "combined.pt"
    torch.save(
        {
            "state": network(4).state_dict(),
            "threshold": 0.5,
            "arm": "bce",
            "config": {
                "schema": 1,
                "width": 4,
                "seed": 17,
                "size": 32,
                "snapshot": "phantom-v1",
            },
        },
        path,
    )
    with pytest.raises(ValueError, match="combined-loss"):
        stress.evaluate(path)

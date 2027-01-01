"""Check published aggregate claims without downloading patient records."""

import json
from pathlib import Path

import pytest

from volume.sources import REVISIONS
from volume.transfer import METHODS

ROOT = Path("results/transfer")


@pytest.mark.parametrize("seed", [17, 23])
def test_mri_evidence(seed):
    audit = json.loads((ROOT / "quality.json").read_text())
    report = json.loads((ROOT / f"seed-{seed}.json").read_text())
    assert report["counts"] == {
        name: group["n"] for name, group in audit["groups"].items()
    }
    for arm in ("bce", "combined"):
        config = report["config"][arm]
        assert config["seed"] == seed
        assert config["sources"] == REVISIONS
    for key in ("internal", "external"):
        site = report[key]
        size = report["counts"][key]
        assert 0 <= site["attribution"]["nonempty"] <= size
        for arm in METHODS:
            row = site[arm]
            assert 0 <= row["iou"] <= row["dice"] <= 1
            assert 0 <= row["below_0.5"] <= size
            groups = row["by_ml"].values()
            assert all(g["n"] >= 5 for g in groups)
            assert sum(g["n"] for g in groups) == size
            assert sum(g["mean"] * g["n"] for g in groups) / size == pytest.approx(
                row["dice"]
            )
        for arm, delta in site["combined_minus"].items():
            assert delta["mean"] == pytest.approx(
                site["combined"]["dice"] - site[arm]["dice"]
            )

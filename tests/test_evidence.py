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


def test_calibration_prevalence_matches_independent_reference_volumes():
    from math import prod

    from volume.cohort import GRID

    trial = json.loads((ROOT / "seed-17.json").read_text())
    audit = json.loads((ROOT.parent / "calibration" / "aggregate.json").read_text())
    assert audit["sources"] == REVISIONS
    assert audit["validation_size"] == trial["counts"]["val"]
    for site in ("internal", "external"):
        native = audit[site]["native"]
        expected = trial[site]["combined"]["reference_ml"] * 1000 / prod(GRID)
        for variant in ("raw", "calibrated"):
            summary = native[variant]
            assert summary["subjects"] == trial["counts"][site]
            assert summary["macro"]["prevalence"] == pytest.approx(expected)
            assert sum(row["voxels"] for row in summary["pooled"]["curve"]) <= (
                prod(GRID) * summary["subjects"]
            )
        for metric, change in native["calibrated_minus_raw"].items():
            assert change["mean"] == pytest.approx(
                native["calibrated"]["macro"][metric] - native["raw"]["macro"][metric]
            )

import pytest

from volume.geometry import reference


def test_corrupt_reference_rejected_before_decoding(tmp_path):
    path = tmp_path / "mask.nii.gz"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        reference(path, "0" * 64)


def test_geometry_cross_checks_expanded_overlap():
    import numpy as np
    import torch

    from volume.boundary import surface
    from volume.geometry import score_case

    truth = np.zeros((4, 4, 155), bool)
    truth[:, :, -3:] = True
    mask = torch.zeros((1, 1, 1, 1, 40), dtype=torch.bool)
    mask[..., 38:] = True
    count = torch.zeros_like(mask, dtype=torch.uint8)
    count[..., 38] = 48
    assert score_case(mask, truth, surface(truth), count)["dice"] == 1
    with pytest.raises(ValueError, match="Dice"):
        score_case(mask, truth, surface(truth), count * 0)


def test_paired_missingness_and_small_group_suppression():
    from volume.geometry import summarize

    pairs = [({"distance": 1.0}, {"distance": 3.0})] * 4 + [
        ({"distance": None}, {"distance": 2.0})
    ]
    assert summarize(pairs)["distance"] == {"n": 4, "missing": 1}
    result = summarize([*pairs, pairs[0]])["distance"]
    assert result["combined_minus_intensity"]["ci95"] == [2, 2]


@pytest.mark.parametrize("seed", [17, 23])
def test_site_measurements_reconcile_with_frozen_trial(seed):
    import json
    from pathlib import Path

    trial = json.loads(Path(f"results/transfer/seed-{seed}.json").read_text())
    geometry = json.loads(Path(f"results/geometry/seed-{seed}.json").read_text())
    for site in ("internal", "external"):
        metrics = geometry[site]
        for row in metrics.values():
            assert row["n"] + row["missing"] == trial["counts"][site]
            assert row["combined"] - row["intensity"] == pytest.approx(
                row["combined_minus_intensity"]["mean"]
            )
        for arm in ("combined", "intensity"):
            assert metrics["dice"][arm] == pytest.approx(trial[site][arm]["dice"])
            assert metrics["bias_ml"][arm] == pytest.approx(
                metrics["extra_ml"][arm] - metrics["missed_ml"][arm]
            )
            assert (
                metrics["within_1mm"][arm]
                <= metrics["within_2mm"][arm]
                <= metrics["within_4mm"][arm]
            )

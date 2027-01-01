import numpy as np
import pytest
import torch

from volume.cohort import partition, pool
from volume.core import scores
from volume.sources import select, validate_index
from volume.transfer import evaluate, native, restore, train


def test_explicit_expert_filter():
    key = "UPENN-GBM-00042_11"
    paths = [
        f"images_structural/{key}/{key}_FLAIR.nii.gz",
        f"images_segm/{key}_segm.nii.gz",
        "images_segm/UPENN-GBM-00042_21_segm.nii.gz",
        f"automated_segm/{key}_automated_approx_segm.nii.gz",
    ]
    rows = [{"rfilename": name} for name in paths]
    assert list(select("UPENN-GBM", rows)) == [(key, rows[0], rows[1])]
    with pytest.raises(ValueError, match="membership"):
        validate_index("UPENN-GBM", [])


def test_partitions():
    keys = [str(i) for i in range(495)]
    external = [f"x{i}" for i in range(147)]
    split = partition(keys, external)
    assert split == partition(keys[::-1], external[::-1])
    assert {k: len(v) for k, v in split.items()} == dict(
        train=395, val=50, internal=50, external=147
    )
    with pytest.raises(ValueError):
        partition(keys, ["1"])


def test_native_against_explicit_upsampling():
    rng = torch.Generator().manual_seed(17)
    truth = torch.rand((1, 8, 12, 155), generator=rng) > 0.7
    counts = (pool(truth.float()) * 64).byte()
    assert counts.sum() == truth.sum()
    mask = torch.rand(counts.shape, generator=rng) > 0.5
    mask[..., -2:] = True
    expected = scores(
        mask.repeat_interleave(4, 1)
        .repeat_interleave(4, 2)
        .repeat_interleave(4, 3)[..., :155],
        truth,
    )
    result = native(mask, counts)
    assert result["dice"] == expected["dice"]
    assert result["iou"] == expected["iou"]
    assert result["predicted_ml"] == (expected["tp"] + expected["fp"]) / 1000


def test_small_transfer(tmp_path, monkeypatch):
    import json

    import volume.transfer as transfer

    monkeypatch.setattr(transfer, "EPOCHS", 1)
    monkeypatch.setattr(transfer, "WIDTH", 4)
    split = {k: [k] for k in ("train", "val", "internal", "external")}
    rng = np.random.default_rng(44)
    for key in split:
        x = rng.normal(size=(1, 60, 60, 40)).astype("float32")
        x[..., 39] = 0
        np.savez(tmp_path / f"{key}.npz", x=x, counts=(x > 1).astype("uint8") * 32)
    for arm in ("combined", "bce"):
        train(tmp_path, split, arm, tmp_path)
        model, config = restore(tmp_path / f"{arm}.pt")
        assert not model.training and config["arm"] == arm
    evaluate(tmp_path, split, tmp_path)
    result = json.loads((tmp_path / "aggregate.json").read_text())
    assert result["counts"]["external"] == 1
    assert 0 <= result["external"]["combined"]["dice"] <= 1


def test_failed_integrity_never_writes(tmp_path, monkeypatch):
    import io

    from volume import sources

    monkeypatch.setattr(sources, "urlopen", lambda *a, **k: io.BytesIO(b"broken"))
    monkeypatch.setattr(sources.time, "sleep", lambda _: None)
    item = {"size": 6, "lfs": {"sha256": "0" * 64}, "rfilename": "sample.nii.gz"}
    path = tmp_path / "out"
    with pytest.raises(ValueError, match="integrity"):
        sources.download(("UPENN-GBM", item, path))
    assert not path.exists()


def test_reject_changed_cache(tmp_path, monkeypatch):
    import hashlib
    import json

    from volume import cohort

    monkeypatch.setattr(cohort, "validate_index", lambda site, pairs: None)
    for site in cohort.REVISIONS:
        (tmp_path / site).mkdir()
        (tmp_path / site / "index.json").write_text(json.dumps([[site, {}, {}]]))
    cache = tmp_path / "blocks"
    cache.mkdir()
    split = partition(["UCSF-PDGM"], ["UPENN-GBM"])
    hashes = {}
    for key in cohort.REVISIONS:
        (cache / f"{key}.npz").write_bytes(b"original")
        hashes[key] = hashlib.sha256(b"original").hexdigest()
    index = cache / "split.json"
    index.write_text(json.dumps({"split": {}, "sha256": hashes}))
    with pytest.raises(ValueError, match="split"):
        cohort.verified_split(tmp_path)
    index.write_text(json.dumps({"split": split, "sha256": hashes}))
    assert cohort.verified_split(tmp_path) == split
    (cache / "UPENN-GBM.npz").write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        cohort.verified_split(tmp_path)


def test_near_duplicate_screen(tmp_path):
    from volume.quality import quality

    x = np.random.default_rng(42).normal(size=(1, 60, 60, 40)).astype("float32")
    for key in ("a", "b"):
        np.savez(tmp_path / f"{key}.npz", x=x, counts=np.zeros_like(x, dtype="uint8"))
    result = quality(tmp_path, dict(train=["a"], external=["b"]))
    assert result["cross_partition"]["train-external"]["above_0_99"] == 1


def test_fixed_grid_and_export(tmp_path):
    import nibabel as nib

    from volume.cohort import AFFINE, GRID, check_grid, compress
    from volume.core import network
    from volume.transfer import infer

    # Keep this offline test independent of patient data.
    def save(values, name):
        image = nib.Nifti1Image(values, AFFINE)
        with pytest.raises(ValueError):
            check_grid(image)
        image.header.set_xyzt_units("mm")
        path = tmp_path / name
        nib.save(image, path)
        return path

    image = np.zeros(GRID, dtype=np.uint8)
    image[80:160, 80:160, 40:120] = 1
    image[100:120, 100:120, 90:100] = 2
    flair = save(image, "sample.nii")
    mask = save((image == 2).astype(np.uint8), "target.nii")
    compress(flair, mask, tmp_path / "blocks.npz")
    with np.load(tmp_path / "blocks.npz") as record:
        assert record["counts"].sum() == 4000
    checkpoint = tmp_path / "weights.pt"
    torch.save(
        dict(schema="block-v1", width=4, threshold=0.5, state=network(4).state_dict()),
        checkpoint,
    )
    out = tmp_path / "export"
    infer(checkpoint, flair, out)
    for name in ("mask", "probability", "saliency", "gradcam"):
        result = nib.load(out / f"{name}.nii.gz")
        check_grid(result)
        assert np.isfinite(result.get_fdata(dtype=np.float32)).all()


def test_reject_ambiguous_catalog_entries():
    row = {"rfilename": "UCSF-PDGM-9999/UCSF-PDGM-9999_tumor_segmentation.nii.gz"}
    with pytest.raises(ValueError, match="Missing FLAIR"):
        list(select("UCSF-PDGM", [row]))
    with pytest.raises(ValueError, match="Duplicate catalog"):
        list(select("UCSF-PDGM", [row, row]))


def test_summary_suppresses_small_volume_groups():
    from volume.transfer import summarize

    rows = [dict(dice=0.8, reference_ml=20.0)] * 4 + [
        dict(dice=0.7, reference_ml=90.0)
    ] * 5
    assert set(summarize(rows)["by_ml"]) == {"50"}

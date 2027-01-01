import json

import pytest

from volume.report import report


def test_report(tmp_path):
    from pathlib import Path

    runs = sorted(Path("results").glob("seed-*"))
    report(runs, tmp_path / "summary")
    actual = json.loads((tmp_path / "summary/summary.json").read_text())
    assert actual == json.loads(Path("results/summary.json").read_text())
    with pytest.raises(ValueError, match="distinct"):
        report(runs + runs, tmp_path / "duplicate")


def test_truncated_audit_stops_before_creating_report(tmp_path):
    from pathlib import Path

    (tmp_path / "study.json").write_bytes(
        Path("results/seed-17/study.json").read_bytes()
    )
    (tmp_path / "deletion.json").write_text("[]")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Incomplete"):
        report([tmp_path], out)
    assert not out.exists()

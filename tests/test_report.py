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

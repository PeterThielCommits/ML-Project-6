"""Run private, aggregate quality control on a trusted FLAIR manifest."""

from collections import Counter
from pathlib import Path

from .data import read_manifest


def inspect(path: Path) -> dict:
    """Validate before computing summaries, retaining no partially valid cohort."""
    groups = read_manifest(path)
    flags = Counter()
    counts = {split: len(pairs) for split, pairs in groups.items()}
    return dict(status="review" if flags else "pass", counts=counts, flags=dict(flags))

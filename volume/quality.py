"""Aggregate-only quality checks on the fixed two-site cohort."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F

from .cohort import verified_split
from .transfer import read


def quality(cache, split):
    summaries = {}
    features = {}
    for name, keys in split.items():
        thumbnails = []
        volumes = []
        for key in keys:
            x, count = read(cache, key)
            if (
                not torch.isfinite(x).all()
                or count.max() > 64
                or count[..., 39].any()
                or count[..., 38].max() > 48
            ):
                raise ValueError("Invalid block data")
            image = F.avg_pool3d(x, 2).flatten()
            if image.std() == 0:
                raise ValueError("Constant thumbnail")
            thumbnails.append(image - image.mean())
            volumes.append(int(count.sum()) / 1000)
        features[name] = F.normalize(torch.stack(thumbnails), dim=1)
        summaries[name] = dict(
            n=len(keys),
            empty=volumes.count(0),
            volume_ml_quartiles=torch.quantile(
                torch.tensor(volumes), torch.tensor([0.25, 0.5, 0.75])
            ).tolist(),
        )
    comparisons = {}
    for left, right in combinations(features, 2):
        corr = features[left] @ features[right].T
        comparisons[f"{left}-{right}"] = dict(
            n=corr.numel(),
            max_pearson=float(corr.max()),
            above_0_99=int((corr > 0.99).sum()),
        )
    return dict(groups=summaries, cross_partition=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            quality(args.root / "blocks", verified_split(args.root)),
            indent=2,
            allow_nan=False,
        )
    )

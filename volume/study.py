"""Paired loss ablation. Each split contains lazy single-subject readers."""

import json
import resource
import time
from functools import partial
from hashlib import sha256
from pathlib import Path

import monai
import numpy as np
import torch

from .core import fit, network, paired, predict, restore_network, scores
from .data import load_pair, phantom, read_manifest


def dataset(path):
    if path is None:
        return [
            [partial(phantom, i) for i in group]
            for group in (range(32), range(32, 40), range(40, 60))
        ], "phantom-v1"
    groups = read_manifest(path)
    digest = sha256(path.read_bytes())
    for pairs in groups.values():
        for pair in pairs:
            for source in pair:
                with source.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        digest.update(chunk)
    return [
        [partial(load_pair, *pair) for pair in groups[key]]
        for key in ("train", "val", "test")
    ], digest.hexdigest()


def calibrate(model, val, size):
    grid = (
        [1.0, 2.0, 3.0, 4.0, 5.0]
        if model is None
        else [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]
    )
    values = []
    for read in val:
        x, y = read()
        p = x if model is None else predict(model, x, size)
        values.append([scores(p >= t, y)["dice"] for t in grid])
    means = np.mean(values, axis=0)
    return grid[means.argmax()], float(means.max())


def evaluate(model, test, size, threshold, seed):
    rows = []
    for i, read in enumerate(test):
        x, y = read()
        start = time.perf_counter()
        p = x if model is None else predict(model, x, size)
        mask = p >= threshold
        elapsed = (time.perf_counter() - start) * 1000
        noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed + i))
        noisy = x + 0.5 * noise * (x != 0)
        q = noisy if model is None else predict(model, noisy, size)
        rows.append(
            dict(
                **scores(mask, y),
                noisy_dice=scores(q >= threshold, y)["dice"],
                ms=elapsed,
            )
        )
    summary = {
        key: float(np.mean([r[key] for r in rows]))
        for key in ("dice", "iou", "noisy_dice", "ms")
    }
    summary["p95_ms"] = float(np.percentile([r["ms"] for r in rows], 95))
    positive = [r["dice"] for r in rows if r["tp"] + r["fn"]]
    summary["positive_dice"] = float(np.mean(positive)) if positive else None
    summary["empty_fp_cases"] = sum(
        r["tp"] + r["fn"] == 0 and r["fp"] > 0 for r in rows
    )
    return rows, summary


def study(out: Path, manifest=None, steps=200, size=32, width=8, seed=17):
    if size < 8 or size % 4 or min(steps, width) < 1 or seed < 0:
        raise ValueError(
            "Require a multiple of four >=8, positive steps and width, nonnegative seed"
        )
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    (train, val, test), snapshot = dataset(manifest)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    config = dict(
        schema=1,
        steps=steps,
        size=size,
        width=width,
        seed=seed,
        snapshot=snapshot,
        counts=list(map(len, (train, val, test))),
        torch=str(torch.__version__),
        monai=str(monai.__version__),
    )
    arms = {}
    for name in ("intensity", "bce", "dice", "combined"):
        torch.manual_seed(seed)
        model = None
        history = []
        tick = time.perf_counter()
        if name != "intensity":
            model = network(width)
            history = fit(model, train, name, steps, size, seed)
        seconds = time.perf_counter() - tick
        threshold, validation = calibrate(model, val, size)
        if model is not None:
            torch.save(
                dict(
                    config=config,
                    state=model.state_dict(),
                    threshold=threshold,
                    arm=name,
                ),
                out / f"{name}.pt",
            )
        rows, summary = evaluate(model, test, size, threshold, seed)
        arms[name] = dict(
            threshold=threshold,
            validation=validation,
            fit_s=seconds,
            loss=history,
            summary=summary,
            rows=rows,
        )
        print(name, summary, flush=True)
    differences = {
        name: paired(
            [
                a["dice"] - b["dice"]
                for a, b in zip(arms["combined"]["rows"], arm["rows"], strict=True)
            ],
            seed,
        )
        for name, arm in arms.items()
        if name != "combined"
    }
    report = dict(
        config=config,
        arms=arms,
        combined_minus=differences,
        seconds=time.perf_counter() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (out / "study.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report, test


def restore(path):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    config = bundle.get("config") if isinstance(bundle, dict) else None
    if not isinstance(config, dict) or config.get("schema") != 1:
        raise ValueError("Expected a patch checkpoint")
    size = config.get("size")
    if type(size) is not int or size < 8 or size % 4:
        raise ValueError("Invalid checkpoint patch size")
    model = restore_network(config["width"], bundle["state"], bundle["threshold"])
    return model, {**config, "arm": bundle.get("arm")}, bundle["threshold"]

"""Fetch public FLAIR and expert masks only, from pinned TCIA mirrors."""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REVISIONS = {
    "UCSF-PDGM": "e9372219cf1cd2fdd52260cd45f7514b4aa7638e",
    "UPENN-GBM": "662f85bd477f2f6306c0702d2e44301b716ae45c",
}
COUNTS = {"UCSF-PDGM": 495, "UPENN-GBM": 147}


FINGERPRINTS = {
    "UCSF-PDGM": "22a0388b46a696be0d5257cd4d4d5406ba19e2adac525c02a130d92f92fca626",
    "UPENN-GBM": "d0dc7558361769a025d14e6be05c59647de1eb98600ca9bbec2667ae7a49cf40",
}


def validate_index(site, pairs):
    payload = [[k, x["lfs"]["sha256"], y["lfs"]["sha256"]] for k, x, y in pairs]
    if hashlib.sha256(json.dumps(payload).encode()).hexdigest() != FINGERPRINTS[site]:
        raise ValueError("Cohort membership or file hashes changed")


def select(site, items):
    files = {}
    for item in items:
        name = item["rfilename"]
        if name in files:
            raise ValueError("Duplicate catalog path")
        files[name] = item
    if site == "UCSF-PDGM":
        pattern = r"(UCSF-PDGM-\d{4})/\1_tumor_segmentation\.nii\.gz"
        prefix = ""
    elif site == "UPENN-GBM":
        pattern = r"images_segm/(UPENN-GBM-\d{5}_11)_segm\.nii\.gz"
        prefix = "images_structural/"
    else:
        raise ValueError("Unknown site")
    for path in sorted(files):
        match = re.fullmatch(pattern, path)
        if match:
            key = match[1]
            flair = f"{prefix}{key}/{key}_FLAIR.nii.gz"
            if flair not in files:
                raise ValueError("Missing FLAIR for expert mask")
            yield key, files[flair], files[path]


def catalog(site):
    rev = REVISIONS[site]
    url = (
        f"https://huggingface.co/api/datasets/MedOtter/{site}/revision/{rev}?blobs=true"
    )
    with urlopen(url, timeout=60) as f:
        index = json.load(f)
    pairs = list(select(site, index["siblings"]))
    if index["sha"] != rev or len(pairs) != COUNTS[site]:
        raise ValueError("Unexpected source revision or count")
    validate_index(site, pairs)
    return pairs


def download(job):
    site, item, dest = job
    size = item["size"]
    sha = item["lfs"]["sha256"]
    if not 0 < size < 100_000_000:
        raise ValueError("Unexpected object size")
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
        return
    url = f"https://huggingface.co/datasets/MedOtter/{site}/resolve/{REVISIONS[site]}/{item['rfilename']}"
    for attempt in range(5):
        try:
            with urlopen(url, timeout=60) as f:
                blob = f.read(size + 1)
            if len(blob) != size or hashlib.sha256(blob).hexdigest() != sha:
                raise ValueError("File integrity failure")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(blob)
            tmp.replace(dest)
            return
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def fetch(root):
    for site in REVISIONS:
        dest = root / site
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        pairs = catalog(site)
        jobs = [
            (site, item, dest / f"{key}_{kind}.nii.gz")
            for key, x, y in pairs
            for item, kind in ((x, "image"), (y, "mask"))
        ]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for i, _ in enumerate(pool.map(download, jobs), 1):
                if i % 50 == 0 or i == len(jobs):
                    print(site, i, len(jobs), flush=True)
        (dest / "index.json").write_text(json.dumps(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    fetch(parser.parse_args().root)

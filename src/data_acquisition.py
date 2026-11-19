"""Data acquisition: download the APTOS 2019 retina photos and build a leakage-free train/test/incoming split.

Usage:
    python -m src.data_acquisition                          # download from Hugging Face (250 MB, no login)
    python -m src.data_acquisition --source aptos.parquet   # reuse a local copy of the parquet file

Dataset: APTOS 2019 Blindness Detection (Asia Pacific Tele-Ophthalmology Society, Aravind Eye Hospital, India),
3,662 colour fundus photographs graded by clinicians on the international 0-4 diabetic-retinopathy scale,
resized to 224x224 (mirror: huggingface.co/datasets/bumbledeep/aptos, MIT licence).

Screening task: No_DR (grade 0) vs DR (grade 1-4): "does this person need to see an eye specialist?".

APTOS is known to contain duplicate photographs (the same eye uploaded twice, sometimes with different grades).
The images carry no patient ID, so we group duplicates by vessel pattern + colour layout and keep every group
inside one split. Otherwise the test score would be inflated by memorised copies.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import random
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import (
    CLASS_NAMES,
    DATASET_URL,
    IMAGE_EXTENSIONS,
    INCOMING_DIR,
    RAW_DIR,
    SAMPLES_DIR,
    SEED,
    TEST_DIR,
    TRAIN_DIR,
)

PARTS = ("train", "test", "incoming")
GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


def grade_to_class(grade: int) -> str:
    return CLASS_NAMES[int(grade > 0)]


def grade_of(filename: str) -> int:
    """Files are named g<grade>_<hash>.png, e.g. 'g2_3f9a1c0b7d2e.png'."""
    return int(Path(filename).name[1])


# --------------------------------------------------------------------------------------
# Download / extract
# --------------------------------------------------------------------------------------
def download_dataset(dest: Path = RAW_DIR) -> Path:
    """Download the APTOS parquet file (images embedded as PNG bytes). Returns its path."""
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "aptos_224.parquet"
    if not target.exists():
        print(f"Downloading {DATASET_URL} ...")
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(DATASET_URL, tmp)
        tmp.replace(target)
    return target


def extract_images(parquet: Path, out_dir: Path = RAW_DIR / "images") -> tuple[list[Path], dict]:
    """Write each image to out_dir as g<grade>_<sha1[:12]>.png.

    Returns (paths, info). Byte-identical images (same SHA-1) are written once; if the copies disagree on
    DR vs No DR, every copy is dropped because the label cannot be trusted.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(parquet).to_pylist()
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    by_digest: dict[str, list[tuple[int, bytes]]] = defaultdict(list)
    for row in table:
        data = row["image"]["bytes"]
        by_digest[hashlib.sha1(data).hexdigest()[:12]].append((int(row["label_code"]), data))
    paths, conflicting = [], 0
    for digest, copies in sorted(by_digest.items()):
        grades = {g for g, _ in copies}
        if len({grade_to_class(g) for g in grades}) > 1:
            conflicting += len(copies)
            continue
        grade, data = max(copies, key=lambda c: c[0])
        path = out_dir / f"g{grade}_{digest}.png"
        with Image.open(io.BytesIO(data)) as img:
            img.convert("RGB").save(path, optimize=True)
        paths.append(path)
    return sorted(paths), {"rows": len(table), "exact_copies_removed": len(table) - len(by_digest),
                           "dropped_conflicting_copies": conflicting}


# --------------------------------------------------------------------------------------
# Near-duplicate grouping (stands in for a patient ID)
# --------------------------------------------------------------------------------------
# Every fundus photo is a round orange disc on black, so whole-image hashes call almost everything a duplicate.
# Instead we compare (1) the fine vessel pattern, which is unique to an eye, and (2) the colour layout.
# Thresholds were chosen by inspecting pairs by eye (see the notebook): true copies score >= 0.9 on vessel
# similarity, or >= 0.75 with an almost identical colour thumbnail (a re-saved / re-scaled copy).
VESSEL_SIM_DUPLICATE = 0.90
VESSEL_SIM_RESCALED = 0.75
COLOUR_MAD_RESCALED = 4.0


def _signatures(path: Path) -> tuple[np.ndarray, np.ndarray]:
    from PIL import ImageFilter

    with Image.open(path) as img:
        rgb = img.convert("RGB")
        colour = np.asarray(rgb.resize((16, 16), Image.BOX), dtype=np.float32).ravel()
        green = rgb.split()[1].resize((64, 64), Image.LANCZOS)
    a = np.asarray(green, dtype=np.float32)
    blurred = np.asarray(green.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32)
    mask = Image.fromarray(((a > 20) * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(9))  # drop the rim
    detail = ((a - blurred) * (np.asarray(mask) > 0)).ravel()
    detail -= detail.mean()
    return detail / (np.linalg.norm(detail) + 1e-6), colour


def duplicate_pairs(paths: list[Path]) -> list[tuple[int, int, float, float]]:
    """Return (i, j, vessel_similarity, colour_mad) for every pair judged to be the same photograph."""
    sigs = [_signatures(p) for p in paths]
    detail = np.stack([s[0] for s in sigs])
    colour = np.stack([s[1] for s in sigs])
    sim = detail @ detail.T
    ii, jj = np.nonzero(np.triu(sim >= VESSEL_SIM_RESCALED, 1))
    out = []
    for i, j in zip(ii.tolist(), jj.tolist()):
        mad = float(np.abs(colour[i] - colour[j]).mean())
        if sim[i, j] >= VESSEL_SIM_DUPLICATE or mad < COLOUR_MAD_RESCALED:
            out.append((i, j, float(sim[i, j]), mad))
    return out


def duplicate_groups(paths: list[Path]) -> list[list[Path]]:
    """Union-find over duplicate pairs: each group is one eye photographed (or uploaded) more than once."""
    parent = list(range(len(paths)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, _, _ in duplicate_pairs(paths):
        parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, p in enumerate(paths):
        groups[find(i)].append(p)
    return list(groups.values())


# --------------------------------------------------------------------------------------
# Split
# --------------------------------------------------------------------------------------
def split_by_group(
    paths: list[Path], test_fraction: float = 0.2, incoming_fraction: float = 0.1, seed: int = SEED
) -> tuple[dict[str, dict[str, list[Path]]], dict]:
    """Assign whole duplicate groups to train / test / incoming, stratified by the group's majority class.

    Groups whose copies disagree on DR vs No DR are dropped (their label is unreliable).
    'incoming' simulates new screening data collected after deployment; it feeds the upload + retrain demo.
    """
    groups = duplicate_groups(paths)
    info = {"images": len(paths), "groups": len(groups), "duplicate_groups": sum(len(g) > 1 for g in groups),
            "images_in_duplicate_groups": sum(len(g) for g in groups if len(g) > 1), "dropped_conflicting": 0}
    by_class: dict[str, list[list[Path]]] = defaultdict(list)
    for g in groups:
        classes = {grade_to_class(grade_of(p.name)) for p in g}
        if len(classes) > 1:
            info["dropped_conflicting"] += len(g)
            continue
        by_class[classes.pop()].append(g)

    rng = random.Random(seed)
    split: dict[str, dict[str, list[Path]]] = {part: defaultdict(list) for part in PARTS}
    for cls in CLASS_NAMES:
        cls_groups = sorted(by_class[cls], key=lambda g: g[0].name)
        rng.shuffle(cls_groups)
        n = len(cls_groups)
        n_test, n_inc = round(n * test_fraction), round(n * incoming_fraction)
        for k, g in enumerate(cls_groups):
            part = "test" if k < n_test else "incoming" if k < n_test + n_inc else "train"
            split[part][cls].extend(g)
    return split, info


def materialise(split: dict[str, dict[str, list[Path]]]) -> None:
    for part, root in zip(PARTS, (TRAIN_DIR, TEST_DIR, INCOMING_DIR)):
        for cls in CLASS_NAMES:
            out = root / cls
            if out.exists():
                shutil.rmtree(out)
            out.mkdir(parents=True)
            for p in split[part][cls]:
                shutil.copy2(p, out / p.name)


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def build_samples(per_class: int = 12, zip_per_class: int = 80, seed: int = SEED) -> None:
    """Small committed demo set from the incoming pool: single images + a bulk-upload zip with class folders."""
    rng = random.Random(seed)
    zip_path = SAMPLES_DIR / "bulk_upload_demo.zip"
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for old in SAMPLES_DIR.iterdir():
        if old.is_dir():
            shutil.rmtree(old)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for cls in CLASS_NAMES:
            paths = list_images(INCOMING_DIR / cls)
            rng.shuffle(paths)
            out = SAMPLES_DIR / cls
            out.mkdir(parents=True)
            for p in paths[:per_class]:
                shutil.copy2(p, out / p.name)
            for p in paths[per_class : per_class + zip_per_class]:
                zf.write(p, f"{cls}/{p.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, help="Existing APTOS parquet file")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--incoming-fraction", type=float, default=0.1)
    parser.add_argument("--keep-raw", action="store_true", help="Keep the downloaded copy in data/raw")
    args = parser.parse_args()

    parquet = args.source or download_dataset()
    paths, extract_info = extract_images(parquet)
    split, info = split_by_group(paths, args.test_fraction, args.incoming_fraction)
    info = {**extract_info, **info}
    materialise(split)
    build_samples()
    print(info)
    for part in PARTS:
        print(f"{part}: { {cls: len(split[part][cls]) for cls in CLASS_NAMES} }")
    if not args.keep_raw:
        shutil.rmtree(RAW_DIR / "images", ignore_errors=True)
        if not args.source:
            shutil.rmtree(RAW_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()

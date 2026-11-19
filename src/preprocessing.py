"""Data processing: image decoding, resizing, tf.data pipelines and dataset feature statistics.

The same `decode_and_resize` function is used for training, evaluation and the API,
so a served image goes through exactly the preprocessing the model was trained on.
Pixel scaling (/255) lives inside the model as a Rescaling layer.
"""

from __future__ import annotations

import io
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from src.config import (
    CHANNELS,
    CLASS_NAMES,
    IMAGE_EXTENSIONS,
    IMG_SIZE,
    SEED,
    STATS_PATH,
    TEST_DIR,
    TRAIN_DIR,
    UPLOAD_DIR,
)

BACKGROUND_THRESHOLD = 15   # fundus photos sit on a black frame; pixels darker than this are not retina
OPTIC_DISC_RADIUS = 28      # px at 224x224; the optic disc is excluded when counting bright lesions
LESION_PRESENT = 0.001      # a photo "has visible bright lesions" above 0.1% of retina pixels
LESION_RATIO = 1.45         # a pixel is a bright lesion when its green value is >= 1.45x the local background
GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


# --------------------------------------------------------------------------------------
# File discovery
# --------------------------------------------------------------------------------------
def list_labelled_images(root: Path) -> tuple[list[str], list[int]]:
    """Return (paths, labels) for every image in root/<class_name>/."""
    paths, labels = [], []
    for label, cls in enumerate(CLASS_NAMES):
        folder = root / cls
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(str(p))
                labels.append(label)
    return paths, labels


def is_image_file(name: str) -> bool:
    return Path(name).suffix.lower() in IMAGE_EXTENSIONS


# --------------------------------------------------------------------------------------
# Single image preprocessing (used by the API)
# --------------------------------------------------------------------------------------
def load_image_array(source: bytes | str | Path) -> np.ndarray:
    """Decode any image (bytes or path) to an RGB float32 array of shape (IMG_SIZE, IMG_SIZE, 3), values 0-255."""
    img = Image.open(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source)
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)


def preprocess_for_model(source: bytes | str | Path) -> np.ndarray:
    """Return a batch of one image ready for model.predict."""
    return load_image_array(source)[np.newaxis, ...]


def validate_image_bytes(data: bytes) -> None:
    """Raise ValueError if the bytes are not a readable image."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
    except Exception as exc:  # noqa: BLE001 - PIL raises many types
        raise ValueError("File is not a valid image") from exc


# --------------------------------------------------------------------------------------
# tf.data pipelines (training / evaluation)
# --------------------------------------------------------------------------------------
def _decode(path, label):
    import tensorflow as tf

    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=CHANNELS, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE), method="bilinear")
    img.set_shape((IMG_SIZE, IMG_SIZE, CHANNELS))
    return img, tf.cast(label, tf.float32)


def make_dataset(paths: list[str], labels: list[int], batch_size: int = 64, shuffle: bool = False, cache: bool = True):
    """Build a batched tf.data.Dataset from file paths and integer labels."""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=False)
    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()
    if shuffle:
        ds = ds.shuffle(4096, seed=SEED)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train_val_split(paths: list[str], labels: list[int], val_fraction: float = 0.1, seed: int = SEED):
    """Stratified random split of the training folder into train/validation lists."""
    from sklearn.model_selection import train_test_split

    return train_test_split(paths, labels, test_size=val_fraction, stratify=labels, random_state=seed)


def load_arrays(paths: Iterable[str]) -> np.ndarray:
    """Load many images to a single numpy array (used for small evaluation sets)."""
    return np.stack([load_image_array(p) for p in paths])


# --------------------------------------------------------------------------------------
# Feature extraction for visualisation and interpretation
# --------------------------------------------------------------------------------------
def grade_from_name(path: str | Path) -> int | None:
    """APTOS files are named g<grade>_<hash>.png. Uploaded files may not carry a grade."""
    name = Path(path).name
    return int(name[1]) if len(name) > 2 and name[0] == "g" and name[1].isdigit() else None


def image_features(path: str | Path) -> dict:
    """Interpretable features of one fundus photograph (computed at its stored 224x224 size)."""
    from PIL import ImageFilter

    with Image.open(path) as img:
        img = img.convert("RGB")
        if img.size != (224, 224):
            img = img.resize((224, 224), Image.BILINEAR)
        rgb = np.asarray(img, dtype=np.float32)
        green_img = img.split()[1]
    green = rgb[:, :, 1]
    retina = rgb.mean(axis=2) > BACKGROUND_THRESHOLD
    # Erode the mask so the bright rim of the disc does not count as a lesion.
    inner = np.asarray(Image.fromarray((retina * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(11))) > 0
    if not inner.any():
        inner = retina if retina.any() else np.ones_like(retina)
    px = rgb[inner]

    # Bright lesions (hard exudates, cotton-wool spots): green >= 1.45x the local background. A relative threshold
    # makes the feature independent of how bright the whole photo is (exposure differs between cameras).
    # Local background = median of a 25 px neighbourhood (computed at half size: same result, ~10x faster).
    half = green_img.resize((112, 112), Image.BILINEAR).filter(ImageFilter.MedianFilter(13))
    background = np.asarray(half.resize(green_img.size, Image.BILINEAR), dtype=np.float32)
    smooth = np.asarray(green_img.filter(ImageFilter.GaussianBlur(8)), dtype=np.float32) * inner
    cy, cx = np.unravel_index(smooth.argmax(), smooth.shape)  # brightest smooth spot = optic disc
    yy, xx = np.mgrid[: green.shape[0], : green.shape[1]]
    search = inner & (((yy - cy) ** 2 + (xx - cx) ** 2) > OPTIC_DISC_RADIUS**2)
    bright_lesion = float(((green > LESION_RATIO * np.maximum(background, 1.0)) & search).sum() / max(search.sum(), 1))

    edges = np.asarray(green_img.filter(ImageFilter.FIND_EDGES), dtype=np.float32)[inner]
    return {
        "grade": grade_from_name(path),
        "retina_fraction": float(retina.mean()),            # share of the frame covered by retina
        "fov_width": float(retina.any(axis=0).mean()),      # 1.0 = disc cropped at the left/right edges
        "mean_r": float(px[:, 0].mean()),
        "mean_g": float(px[:, 1].mean()),
        "mean_b": float(px[:, 2].mean()),
        "brightness": float(px.mean()),
        "bright_lesion": bright_lesion,
        "sharpness": float(edges.var()),                    # variance of the edge filter: focus / detail
    }


def _hist(values: list[float], bins: np.ndarray) -> list[int]:
    counts, _ = np.histogram(np.clip(values, bins[0], bins[-1] - 1e-9), bins=bins)
    return counts.tolist()


def _mean_image(paths: list[str], n: int = 300, size: int = 96) -> list:
    arrs = []
    for p in paths[:n]:
        with Image.open(p) as img:
            arrs.append(np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32))
    return np.mean(arrs, axis=0).round().astype(int).tolist() if arrs else []


def _count(root: Path) -> dict:
    return {
        cls: sum(1 for p in (root / cls).glob("*") if is_image_file(p.name)) if (root / cls).is_dir() else 0
        for cls in CLASS_NAMES
    }


def compute_dataset_stats(sample_per_class: int = 800, seed: int = SEED, save: bool = True) -> dict:
    """Summarise the dataset for the dashboard: class / grade counts and per-class feature distributions."""
    rng = random.Random(seed)
    counts = {name: _count(root) for name, root in (("train", TRAIN_DIR), ("test", TEST_DIR), ("uploads", UPLOAD_DIR))}

    paths, labels = list_labelled_images(TRAIN_DIR)
    grade_counts = [0] * len(GRADE_NAMES)
    for p in paths:
        g = grade_from_name(p)
        if g is not None:
            grade_counts[g] += 1

    features: dict[str, list[dict]] = {}
    mean_images = {}
    for label, cls in enumerate(CLASS_NAMES):
        cls_paths = [p for p, lab in zip(paths, labels) if lab == label]
        rng.shuffle(cls_paths)
        chosen = cls_paths[:sample_per_class]
        features[cls] = [image_features(p) for p in chosen]
        mean_images[cls] = _mean_image(chosen)

    distributions = {}
    specs = {
        "bright_lesion": np.linspace(0, 0.01, 21),
        "mean_g": np.linspace(20, 140, 31),
        "fov_width": np.linspace(0.5, 1.0, 26),
        "sharpness": np.linspace(0, 800, 33),
        "brightness": np.linspace(20, 140, 31),
    }
    for key, bins in specs.items():
        values = {cls: [f[key] for f in features[cls]] for cls in CLASS_NAMES}
        distributions[key] = {
            "bins": [round(float(b), 4) for b in bins],
            "counts": {cls: _hist(values[cls], bins) for cls in CLASS_NAMES},
            "mean": {cls: float(np.mean(values[cls])) for cls in CLASS_NAMES},
            "median": {cls: float(np.median(values[cls])) for cls in CLASS_NAMES},
        }

    all_feats = [f for cls in CLASS_NAMES for f in features[cls]]
    by_grade = {}
    for key in ("bright_lesion", "mean_g", "sharpness", "fov_width"):
        by_grade[key] = [
            float(np.median([f[key] for f in all_feats if f["grade"] == g])) if any(f["grade"] == g for f in all_feats) else None
            for g in range(len(GRADE_NAMES))
        ]
    # Share of photos with visible bright lesions (> 0.1% of retina pixels), per DR grade.
    by_grade["lesion_present"] = [
        float(np.mean([f["bright_lesion"] > LESION_PRESENT for f in all_feats if f["grade"] == g]))
        if any(f["grade"] == g for f in all_feats) else None
        for g in range(len(GRADE_NAMES))
    ]
    lesion_present = {cls: float(np.mean([f["bright_lesion"] > LESION_PRESENT for f in features[cls]])) for cls in CLASS_NAMES}
    channel_means = {
        cls: {c: float(np.mean([f[f"mean_{c}"] for f in features[cls]])) for c in ("r", "g", "b")} for cls in CLASS_NAMES
    }

    stats = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sample_per_class": sample_per_class,
        "class_names": CLASS_NAMES,
        "grade_names": GRADE_NAMES,
        "counts": counts,
        "grade_counts": grade_counts,
        "distributions": distributions,
        "by_grade": by_grade,
        "lesion_present": lesion_present,
        "channel_means": channel_means,
        "mean_images": mean_images,
    }
    if save:
        STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATS_PATH.write_text(json.dumps(stats))
    return stats


if __name__ == "__main__":
    s = compute_dataset_stats()
    print(json.dumps({k: v for k, v in s.items() if k in ("counts", "grade_counts", "channel_means", "by_grade")}, indent=2))
    for key, d in s["distributions"].items():
        print(key, {c: round(m, 4) for c, m in d["median"].items()})

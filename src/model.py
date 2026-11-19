"""Model creation, training, evaluation, versioning and retraining."""

from __future__ import annotations

import json
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from src.config import (
    ARCHIVE_DIR,
    BATCH_SIZE,
    CLASS_NAMES,
    EPOCHS,
    IMG_SIZE,
    LEARNING_RATE,
    MODEL_NAME,
    MODEL_PATH,
    MODELS_DIR,
    PROMOTION_TOLERANCE,
    REGISTRY_PATH,
    REPLAY_SAMPLES_PER_CLASS,
    RETRAIN_EPOCHS,
    RETRAIN_LEARNING_RATE,
    SEED,
    TEST_DIR,
    TRAIN_DIR,
    UPLOAD_DIR,
)
from src.preprocessing import list_labelled_images, make_dataset, train_val_split

ProgressFn = Callable[[str, float], None]


# --------------------------------------------------------------------------------------
# Architecture
# --------------------------------------------------------------------------------------
FINE_TUNE_LAYERS = 40   # top MobileNetV2 layers unfrozen in stage 2 (block 13 onwards)
HEAD_EPOCHS = 8         # stage 1: train only the new classification head


def augmentation_block(x):
    """Augmentation layers are part of the graph: active in fit(), automatically off at inference.

    A retina photo has no natural orientation (left/right eyes, rotated cameras) and clinics frame and expose
    photos differently (Data insights, feature 4), so we randomise exactly those nuisance factors.
    """
    from keras import layers

    x = layers.RandomFlip("horizontal_and_vertical", name="aug_flip")(x)
    x = layers.RandomRotation(0.5, fill_mode="constant", name="aug_rotate")(x)
    x = layers.RandomZoom((-0.1, 0.1), fill_mode="constant", name="aug_zoom")(x)
    x = layers.RandomContrast(0.2, name="aug_contrast")(x)
    return x


def build_model(img_size: int = IMG_SIZE, learning_rate: float = LEARNING_RATE, weights: str | None = "imagenet"):
    """Transfer-learning CNN: MobileNetV2 (ImageNet) backbone + a small sigmoid head.

    Only 2,490 training photos is too few to learn retinal features from scratch, so we reuse a backbone that
    already detects edges, blobs and textures, and train it in two stages (see `train_model`).
    The model takes raw 0-255 RGB pixels: scaling to [-1, 1] is the Rescaling layer inside the graph.
    """
    import keras
    from keras import layers

    keras.utils.set_random_seed(SEED)
    inputs = keras.Input(shape=(img_size, img_size, 3), name="image")
    x = augmentation_block(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="to_minus1_1")(x)
    base = keras.applications.MobileNetV2(input_shape=(img_size, img_size, 3), include_top=False, weights=weights)
    base.trainable = False
    x = base(x, training=False)  # keep BatchNorm statistics frozen, also while fine-tuning
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="drop_head")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_dr")(x)

    model = keras.Model(inputs, outputs, name="retina_mobilenetv2")
    compile_model(model, learning_rate)
    return model


def backbone(model):
    return next(layer for layer in model.layers if layer.name.startswith("mobilenetv2"))


def unfreeze_top(model, n_layers: int = FINE_TUNE_LAYERS, learning_rate: float = 1e-4):
    """Stage 2: unfreeze the top of the backbone (BatchNorm layers stay frozen) and recompile with a lower LR."""
    from keras import layers

    base = backbone(model)
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    return compile_model(model, learning_rate)


def compile_model(model, learning_rate: float):
    import keras

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def load_model(path: Path = MODEL_PATH):
    """Load a saved .h5 model.

    We rebuild the architecture in code and load the weights into it, rather than calling
    keras.models.load_model: in Keras 3.15 a model deserialised from .h5 cannot be saved again (its augmentation
    layers carry TrackedList configs that fail to deepcopy), which would break retraining. Rebuilding also gives
    the exact frozen / trainable layout used for fine-tuning. Falls back to plain loading for other architectures.
    """
    import keras

    try:
        model = build_model(weights=None)
        unfreeze_top(model)
        model.load_weights(path)
    except (ValueError, KeyError) as exc:
        print(f"load_model: rebuilding failed ({exc}); falling back to keras.models.load_model")
        model = keras.models.load_model(path, compile=False)
    return compile_model(model, LEARNING_RATE)


def training_callbacks(patience: int = 4):
    import keras

    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]


class _ProgressCallback:
    """Adapter that reports epoch progress to a plain function (used by the API status endpoint)."""

    def __new__(cls, progress: ProgressFn, epochs: int, start: float, span: float):
        import keras

        class _CB(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                msg = f"epoch {epoch + 1}/{epochs} - val_accuracy {logs.get('val_accuracy', 0):.4f}"
                progress(msg, start + span * (epoch + 1) / epochs)

        return _CB()


# --------------------------------------------------------------------------------------
# Training & evaluation
# --------------------------------------------------------------------------------------
def train_model(train_dir: Path = TRAIN_DIR, epochs: int = EPOCHS, batch_size: int = BATCH_SIZE, verbose: int = 2):
    """Train a fresh model on train_dir (10% held out for validation). Returns (model, history).

    Stage 1 trains the head on a frozen backbone (lr 1e-3); stage 2 fine-tunes the top 40 backbone layers
    (lr 1e-4). Both stages use early stopping on validation loss; `history` concatenates the two.
    """
    paths, labels = list_labelled_images(train_dir)
    tr_p, va_p, tr_y, va_y = train_val_split(paths, labels)
    train_ds = make_dataset(tr_p, tr_y, batch_size, shuffle=True)
    val_ds = make_dataset(va_p, va_y, batch_size)
    model = build_model()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=min(HEAD_EPOCHS, epochs),
                   callbacks=training_callbacks(3), verbose=verbose)
    unfreeze_top(model)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=max(epochs - HEAD_EPOCHS, 1),
                   callbacks=training_callbacks(), verbose=verbose)
    history = _History({k: h1.history[k] + h2.history.get(k, []) for k in h1.history})
    history.stage1_epochs = len(h1.history["loss"])
    return model, history


class _History:
    def __init__(self, history: dict):
        self.history = history
        self.stage1_epochs = 0


def predict_proba(model, paths: list[str], batch_size: int = 256) -> np.ndarray:
    ds = make_dataset(paths, [0] * len(paths), batch_size, cache=False)
    return model.predict(ds, verbose=0).ravel()


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    both = len(set(y_true.tolist())) == 2
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both else None,
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "confusion_matrix": cm.tolist(),
        "report": classification_report(
            y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
    }


def evaluate_model(model, test_dir: Path = TEST_DIR, max_samples: int | None = None, seed: int = SEED) -> dict:
    """Evaluate on the held-out test folder (optionally a stratified random subset for speed)."""
    paths, labels = list_labelled_images(test_dir)
    if max_samples and max_samples < len(paths):
        idx = list(range(len(paths)))
        random.Random(seed).shuffle(idx)
        idx = idx[:max_samples]
        paths = [paths[i] for i in idx]
        labels = [labels[i] for i in idx]
    t0 = time.perf_counter()
    probs = predict_proba(model, paths)
    metrics = compute_metrics(labels, probs)
    metrics["seconds"] = round(time.perf_counter() - t0, 2)
    return metrics


# --------------------------------------------------------------------------------------
# Model registry (versioning)
# --------------------------------------------------------------------------------------
def read_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return {"current_version": None, "versions": []}


def write_registry(registry: dict) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(registry, indent=2))
    tmp.replace(REGISTRY_PATH)  # atomic, so other containers never read half a file


def _slim(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if k != "report"}


def register_model(model, metrics: dict, kind: str, extra: dict | None = None, promote: bool = True) -> dict:
    """Save a new model version and (optionally) make it the served model."""
    registry = read_registry()
    version = max([v["version"] for v in registry["versions"]], default=0) + 1
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    version_path = MODELS_DIR / f"{MODEL_NAME}_v{version}.h5"
    model.save(version_path, include_optimizer=False)  # ~9 MB; the optimiser is rebuilt by compile_model
    entry = {
        "version": version,
        "file": version_path.name,
        "kind": kind,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "promoted": promote,
        "test_metrics": _slim(metrics),
        **(extra or {}),
    }
    registry["versions"].append(entry)
    if promote:
        tmp = MODEL_PATH.with_suffix(".tmp.h5")
        shutil.copy2(version_path, tmp)
        tmp.replace(MODEL_PATH)
        registry["current_version"] = version
    write_registry(registry)
    return entry


# --------------------------------------------------------------------------------------
# Retraining
# --------------------------------------------------------------------------------------
def pending_uploads() -> dict[str, int]:
    paths, labels = list_labelled_images(UPLOAD_DIR)
    return {cls: labels.count(i) for i, cls in enumerate(CLASS_NAMES)} | {"total": len(paths)}


def retrain(
    progress: ProgressFn | None = None,
    epochs: int = RETRAIN_EPOCHS,
    replay_per_class: int = REPLAY_SAMPLES_PER_CLASS,
    eval_samples: int | None = None,
    trigger: str = "manual",
) -> dict:
    """Fine-tune the current model on newly uploaded data plus a replay sample of old data.

    The candidate is compared with the current model on the same held-out test set and is only
    promoted if it is not worse by more than PROMOTION_TOLERANCE accuracy. Uploaded images are
    then moved into data/train (promoted) or data/archive (rejected), so the queue is emptied.
    """
    progress = progress or (lambda msg, frac: print(f"[{frac:.0%}] {msg}"))
    t0 = time.perf_counter()

    new_paths, new_labels = list_labelled_images(UPLOAD_DIR)
    if not new_paths:
        raise ValueError("No uploaded images to retrain on. Upload labelled images first.")
    progress(f"found {len(new_paths)} uploaded images", 0.02)

    # Replay: a random sample of the existing training data guards against catastrophic forgetting.
    old_paths, old_labels = list_labelled_images(TRAIN_DIR)
    rng = random.Random(int(time.time()))
    replay_p, replay_y = [], []
    for label in range(len(CLASS_NAMES)):
        cls_paths = [p for p, y in zip(old_paths, old_labels) if y == label]
        chosen = rng.sample(cls_paths, min(replay_per_class, len(cls_paths)))
        replay_p += chosen
        replay_y += [label] * len(chosen)

    all_p, all_y = new_paths + replay_p, new_labels + replay_y
    tr_p, va_p, tr_y, va_y = train_val_split(all_p, all_y, val_fraction=0.15)
    train_ds = make_dataset(tr_p, tr_y, BATCH_SIZE, shuffle=True)
    val_ds = make_dataset(va_p, va_y, BATCH_SIZE)

    progress("evaluating current model", 0.05)
    current = load_model()
    baseline = evaluate_model(current, max_samples=eval_samples)

    progress("fine-tuning", 0.15)
    candidate = load_model()
    compile_model(candidate, RETRAIN_LEARNING_RATE)
    history = candidate.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=training_callbacks(patience=2) + [_ProgressCallback(progress, epochs, 0.15, 0.7)],
        verbose=0,
    )

    progress("evaluating candidate model", 0.88)
    cand_metrics = evaluate_model(candidate, max_samples=eval_samples)
    promote = cand_metrics["accuracy"] >= baseline["accuracy"] - PROMOTION_TOLERANCE

    entry = register_model(
        candidate,
        cand_metrics,
        kind="retrain",
        promote=promote,
        extra={
            "trigger": trigger,
            "parent_version": read_registry().get("current_version"),
            "new_images": len(new_paths),
            "replay_images": len(replay_p),
            "epochs_run": len(history.history["loss"]),
            "baseline_test_metrics": _slim(baseline),
        },
    )

    # Empty the upload queue.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    for p, y in zip(new_paths, new_labels):
        dest_root = TRAIN_DIR if promote else ARCHIVE_DIR / f"rejected_{stamp}"
        dest = dest_root / CLASS_NAMES[y] / Path(p).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest = dest.with_name(f"{dest.stem}_{stamp}{dest.suffix}")
        shutil.move(p, dest)

    progress("done", 1.0)
    return {
        "promoted": promote,
        "version": entry["version"],
        "baseline": _slim(baseline),
        "candidate": _slim(cand_metrics),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "new_images": len(new_paths),
        "replay_images": len(replay_p),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    """Train from scratch, evaluate on the test set and register as the served model."""
    import argparse

    parser = argparse.ArgumentParser(description="Train or retrain the retinopathy CNN")
    parser.add_argument("--retrain", action="store_true", help="fine-tune on data/uploads instead of training from scratch")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    if args.retrain:
        print(json.dumps(retrain(epochs=args.epochs or RETRAIN_EPOCHS, trigger="cli"), indent=2))
        return
    model, history = train_model(epochs=args.epochs or EPOCHS)
    metrics = evaluate_model(model)
    entry = register_model(model, metrics, kind="initial", extra={"epochs_run": len(history.history["loss"])})
    print(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()

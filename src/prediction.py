"""Model testing / prediction helpers.

`Predictor` keeps the served model in memory and reloads it automatically when a retrain
promotes a new version (it watches the model file's modification time). This lets several
API containers that share the models/ volume pick up a retrained model without a restart.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from src.config import CLASS_NAMES, MODEL_PATH
from src.preprocessing import preprocess_for_model


def interpret(prob_positive: float, threshold: float = 0.5) -> dict:
    """Turn P(DR) into a label, a confidence and a referral recommendation."""
    label_idx = int(prob_positive >= threshold)
    confidence = prob_positive if label_idx else 1 - prob_positive
    return {
        "label": CLASS_NAMES[label_idx],
        "label_index": label_idx,
        "confidence": round(float(confidence), 4),
        "probabilities": {
            CLASS_NAMES[0]: round(float(1 - prob_positive), 4),
            CLASS_NAMES[1]: round(float(prob_positive), 4),
        },
        "referral": "Refer to an eye specialist" if label_idx else "Routine re-screen in 12 months",
    }


class Predictor:
    def __init__(self, model_path: Path = MODEL_PATH, check_interval: float = 5.0):
        self.model_path = Path(model_path)
        self.check_interval = check_interval
        self._lock = threading.Lock()
        # One inference at a time per process. FastAPI runs sync endpoints on a thread pool, and concurrent
        # TensorFlow calls on a 1-CPU container thrash: measured 23.5 req/s with 1 client vs 7.5 req/s with 16.
        # Queueing requests behind this lock keeps throughput at the single-request rate.
        self._infer_lock = threading.Lock()
        self._model = None
        self._mtime = None
        self._last_check = 0.0
        self.loaded_at: float | None = None

    @property
    def ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        from src.model import load_model

        mtime = self.model_path.stat().st_mtime
        model = load_model(self.model_path)
        model(np.zeros((1, *model.input_shape[1:]), dtype=np.float32), training=False)  # warm-up
        with self._lock:
            self._model, self._mtime, self.loaded_at = model, mtime, time.time()

    def maybe_reload(self) -> bool:
        now = time.time()
        if now - self._last_check < self.check_interval:
            return False
        self._last_check = now
        try:
            mtime = self.model_path.stat().st_mtime
        except FileNotFoundError:
            return False
        if self._model is None or mtime != self._mtime:
            self.load()
            return True
        return False

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        self.maybe_reload()
        if self._model is None:
            raise RuntimeError("Model not loaded")
        with self._lock:
            model = self._model
        with self._infer_lock:
            return np.asarray(model(batch, training=False)).ravel()

    def predict_image(self, source: bytes | str | Path) -> dict:
        t0 = time.perf_counter()
        prob = float(self.predict_proba(preprocess_for_model(source))[0])
        result = interpret(prob)
        result["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return result


def predict_file(path: str | Path, model_path: Path = MODEL_PATH) -> dict:
    """Convenience one-shot prediction for scripts and the notebook."""
    p = Predictor(model_path)
    p.load()
    return p.predict_image(path)


if __name__ == "__main__":
    import json
    import sys

    for f in sys.argv[1:]:
        print(f, json.dumps(predict_file(f)))

"""FastAPI service: prediction, bulk upload, retraining (manual + automatic triggers), evaluation and monitoring.

Run locally:  uvicorn api.main:app --reload
"""

from __future__ import annotations

import fcntl
import io
import json
import os
import re
import socket
import threading
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from api import storage
from src import model as model_lib
from src.config import (
    AUTO_RETRAIN_THRESHOLD,
    CLASS_NAMES,
    MODEL_PATH,
    REPORTS_DIR,
    SAMPLES_DIR,
    STATS_PATH,
    UPLOAD_DIR,
)
from src.prediction import Predictor
from src.preprocessing import compute_dataset_stats, is_image_file, validate_image_bytes

STATIC_DIR = Path(__file__).parent / "static"
STATUS_PATH = REPORTS_DIR / "retrain_status.json"
LOCK_PATH = REPORTS_DIR / "retrain.lock"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
DRIFT_WINDOW = 50
DRIFT_ACCURACY_FLOOR = 0.85

CONTAINER = os.environ.get("CONTAINER_NAME") or socket.gethostname()
STARTED_AT = time.time()
COUNTERS = {"requests": 0, "errors": 0, "predictions": 0}

@asynccontextmanager
async def lifespan(_: FastAPI):
    _startup()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Diabetic Retinopathy Screening API",
    description="Predicts whether a retina (fundus) photograph shows diabetic retinopathy (DR) or not (No_DR), and supports "
    "bulk upload of new labelled images, retraining and production evaluation.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
predictor = Predictor(MODEL_PATH)


# --------------------------------------------------------------------------------------
# Lifecycle & middleware
# --------------------------------------------------------------------------------------
def _startup() -> None:
    storage.init_db()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists():
        predictor.load()
    # A retrain interrupted by a restart must not stay "running" forever.
    status = read_status()
    if status.get("state") == "running" and not _lock_is_held():
        write_status({**status, "state": "failed", "message": "interrupted by restart"})


@app.middleware("http")
async def _count(request: Request, call_next):
    COUNTERS["requests"] += 1
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        COUNTERS["errors"] += 1
        raise
    if response.status_code >= 500:
        COUNTERS["errors"] += 1
    response.headers["X-Container"] = CONTAINER
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return response


def current_version():
    return model_lib.read_registry().get("current_version")


# --------------------------------------------------------------------------------------
# Health / uptime / model info
# --------------------------------------------------------------------------------------
@app.get("/health", tags=["monitoring"])
def health():
    predictor.maybe_reload()
    return {
        "status": "ok" if predictor.ready else "degraded",
        "model_loaded": predictor.ready,
        "model_version": current_version(),
        "container": CONTAINER,
        "started_at": datetime.fromtimestamp(STARTED_AT, timezone.utc).isoformat(),
        "uptime_seconds": round(time.time() - STARTED_AT, 1),
        "model_loaded_at": datetime.fromtimestamp(predictor.loaded_at, timezone.utc).isoformat()
        if predictor.loaded_at
        else None,
        "requests_served": COUNTERS["requests"],
        "predictions_served": COUNTERS["predictions"],
        "errors": COUNTERS["errors"],
        "retraining": read_status().get("state") == "running",
    }


@app.get("/model", tags=["model"])
def model_info():
    registry = model_lib.read_registry()
    current = next((v for v in registry["versions"] if v["version"] == registry["current_version"]), None)
    return {"current": current, "versions": registry["versions"][::-1], "class_names": CLASS_NAMES}


# --------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------
@app.post("/predict", tags=["prediction"])
def predict(background: BackgroundTasks, file: UploadFile = File(..., description="A single fundus (retina) photograph")):
    if not predictor.ready and not MODEL_PATH.exists():
        raise HTTPException(503, "No trained model available yet")
    data = file.file.read()
    try:
        validate_image_bytes(data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    t0 = time.perf_counter()
    result = predictor.predict_image(data)
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    pid = uuid.uuid4().hex[:12]
    version = current_version()
    result.update({"prediction_id": pid, "model_version": version, "container": CONTAINER, "filename": file.filename})
    COUNTERS["predictions"] += 1
    background.add_task(storage.log_prediction, pid, file.filename, result, version, CONTAINER)
    return result


class Feedback(BaseModel):
    true_label: str


@app.post("/predict/{prediction_id}/feedback", tags=["prediction"])
def feedback(prediction_id: str, body: Feedback):
    """Record the confirmed diagnosis for a past prediction (used for live production accuracy)."""
    if body.true_label not in CLASS_NAMES:
        raise HTTPException(400, f"true_label must be one of {CLASS_NAMES}")
    if not storage.set_feedback(prediction_id, body.true_label):
        raise HTTPException(404, "Unknown prediction id")
    started = check_triggers()
    return {"ok": True, "retrain_triggered": started}


# --------------------------------------------------------------------------------------
# Upload of new training data
# --------------------------------------------------------------------------------------
def _save_upload(data: bytes, name: str, label: str) -> bool:
    if not is_image_file(name):
        return False
    try:
        validate_image_bytes(data)
    except ValueError:
        return False
    dest_dir = UPLOAD_DIR / label
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(PurePosixPath(name).name).stem[:80]
    dest = dest_dir / f"{stem}_{uuid.uuid4().hex[:6]}{Path(name).suffix.lower()}"
    dest.write_bytes(data)
    return True


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _label_from_path(name: str, default: str | None) -> str | None:
    """Take the label from a folder name in the path ('DR/x.png', 'no dr/y.jpg', 'No_DR/z.png')."""
    parts = [_norm(part) for part in PurePosixPath(name).parts[:-1]]
    for cls in CLASS_NAMES:
        if _norm(cls) in parts:
            return cls
    return default


@app.post("/upload", tags=["retraining"])
async def upload(
    files: list[UploadFile] = File(..., description="Images, or .zip archives (optionally with DR/ and No_DR/ folders)"),
    label: str | None = Form(None, description="Class for all files: DR or No_DR (optional for zips with class folders)"),
):
    if label is not None and label not in CLASS_NAMES:
        raise HTTPException(400, f"label must be one of {CLASS_NAMES}")
    saved = {cls: 0 for cls in CLASS_NAMES}
    skipped: list[str] = []
    total_bytes = 0
    for f in files:
        data = await f.read()
        total_bytes += len(data)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Upload too large (max 200 MB per request)")
        name = f.filename or "upload"
        if name.lower().endswith(".zip"):
            try:
                zf = zipfile.ZipFile(io.BytesIO(data))
            except zipfile.BadZipFile:
                skipped.append(name)
                continue
            for info in zf.infolist():
                if info.is_dir() or "__MACOSX" in info.filename or PurePosixPath(info.filename).name.startswith("."):
                    continue
                cls = _label_from_path(info.filename, label)
                if cls and _save_upload(zf.read(info), info.filename, cls):
                    saved[cls] += 1
                else:
                    skipped.append(info.filename)
        else:
            cls = _label_from_path(name, label)
            if cls and _save_upload(data, name, cls):
                saved[cls] += 1
            else:
                skipped.append(name)
    if not sum(saved.values()):
        raise HTTPException(400, "No valid labelled images found. Pick a label or use class folders in the zip.")
    started = check_triggers()
    return {
        "saved": saved,
        "skipped": skipped[:50],
        "skipped_count": len(skipped),
        "pending": model_lib.pending_uploads(),
        "auto_retrain_threshold": AUTO_RETRAIN_THRESHOLD,
        "retrain_triggered": started,
    }


@app.get("/uploads", tags=["retraining"])
def uploads():
    return {"pending": model_lib.pending_uploads(), "auto_retrain_threshold": AUTO_RETRAIN_THRESHOLD}


# --------------------------------------------------------------------------------------
# Retraining (manual button + automatic triggers). Status is a shared file so every container sees it.
# --------------------------------------------------------------------------------------
def read_status() -> dict:
    try:
        return json.loads(STATUS_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {"state": "idle"}


def write_status(status: dict) -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_PATH.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(status))
    tmp.replace(STATUS_PATH)


def _lock_is_held() -> bool:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True


def _run_retrain(trigger: str, lock_fh) -> None:
    started = time.time()

    def progress(msg: str, frac: float) -> None:
        write_status({"state": "running", "trigger": trigger, "message": msg, "progress": round(frac, 3),
                      "started_at": started, "container": CONTAINER})

    try:
        result = model_lib.retrain(progress=progress, trigger=trigger)
        result["trigger"] = trigger
        storage.log_retrain(trigger, result)
        storage.log_evaluation(result["version"], f"retrain-candidate ({'promoted' if result['promoted'] else 'rejected'})",
                               result["candidate"])
        predictor.maybe_reload()
        write_status({"state": "completed", "trigger": trigger, "progress": 1.0, "message": "promoted" if result["promoted"]
                      else "candidate rejected (worse than current model)", "result": result,
                      "started_at": started, "finished_at": time.time(), "container": CONTAINER})
        try:
            compute_dataset_stats(sample_per_class=250)
        except Exception as exc:  # noqa: BLE001
            print(f"stats refresh failed: {exc}")
    except Exception as exc:  # noqa: BLE001
        write_status({"state": "failed", "trigger": trigger, "message": str(exc), "started_at": started,
                      "finished_at": time.time(), "container": CONTAINER})
    finally:
        fcntl.flock(lock_fh, fcntl.LOCK_UN)
        lock_fh.close()


def start_retrain(trigger: str) -> bool:
    """Start retraining in a background thread. Returns False if a retrain is already running anywhere."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = open(LOCK_PATH, "a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return False
    write_status({"state": "running", "trigger": trigger, "message": "starting", "progress": 0.0,
                  "started_at": time.time(), "container": CONTAINER})
    threading.Thread(target=_run_retrain, args=(trigger, fh), daemon=True, name="retrain").start()
    return True


def check_triggers() -> bool:
    """Automatic retraining triggers.

    1. Volume: enough new labelled images are waiting (AUTO_RETRAIN_THRESHOLD).
    2. Performance drift: accuracy on the last 50 predictions with confirmed labels fell below 85%
       and there is new data to learn from.
    """
    pending = model_lib.pending_uploads()["total"]
    if pending == 0:
        return False
    if pending >= AUTO_RETRAIN_THRESHOLD:
        return start_retrain(f"auto: {pending} new images >= threshold {AUTO_RETRAIN_THRESHOLD}")
    acc = storage.recent_feedback_accuracy(DRIFT_WINDOW)
    if acc is not None and acc < DRIFT_ACCURACY_FLOOR:
        return start_retrain(f"auto: live accuracy {acc:.2f} < {DRIFT_ACCURACY_FLOOR}")
    return False


@app.post("/retrain", tags=["retraining"])
def retrain():
    if model_lib.pending_uploads()["total"] == 0:
        raise HTTPException(400, "No uploaded images waiting. Upload labelled data first.")
    if not start_retrain("manual"):
        raise HTTPException(409, "A retraining job is already running")
    return {"started": True, "status": read_status()}


@app.get("/retrain/status", tags=["retraining"])
def retrain_status():
    return {**read_status(), "pending": model_lib.pending_uploads()}


@app.get("/retrain/history", tags=["retraining"])
def retrain_history():
    return storage.list_retrains()


# --------------------------------------------------------------------------------------
# Evaluation in production
# --------------------------------------------------------------------------------------
@app.post("/evaluate", tags=["evaluation"])
def evaluate(samples: int = 729):
    """Score the live model on a random subset of the held-out, duplicate-free test set."""
    if not predictor.ready:
        raise HTTPException(503, "Model not loaded")
    with predictor._lock:  # noqa: SLF001 - reuse the loaded model
        model = predictor._model  # noqa: SLF001
    metrics = model_lib.evaluate_model(model, max_samples=max(50, min(samples, 2000)))
    metrics.pop("report", None)
    version = current_version()
    storage.log_evaluation(version, f"test-set ({metrics['n']} images)", metrics)
    return {"model_version": version, "metrics": metrics}


@app.get("/evaluate/history", tags=["evaluation"])
def evaluation_history():
    return storage.list_evaluations()


@app.get("/metrics/production", tags=["monitoring"])
def production_metrics(window_seconds: int = 3600):
    return storage.production_summary(window_seconds)


# --------------------------------------------------------------------------------------
# Visualisation data and demo samples
# --------------------------------------------------------------------------------------
@app.get("/stats", tags=["visualisation"])
def stats():
    if not STATS_PATH.exists():
        compute_dataset_stats(sample_per_class=250)
    data = json.loads(STATS_PATH.read_text())
    data["counts"]["uploads"] = {k: v for k, v in model_lib.pending_uploads().items() if k != "total"}
    return data


@app.get("/samples", tags=["visualisation"])
def samples():
    out = []
    for cls in CLASS_NAMES:
        folder = SAMPLES_DIR / cls
        if folder.is_dir():
            out += [{"label": cls, "url": f"/samples/{cls}/{p.name}"} for p in sorted(folder.iterdir()) if is_image_file(p.name)]
    return out


if SAMPLES_DIR.is_dir():
    app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.exception_handler(RuntimeError)
async def _runtime_error(_: Request, exc: RuntimeError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})

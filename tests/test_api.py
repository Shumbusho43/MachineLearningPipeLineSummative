"""API smoke tests. Run with:  pytest -q  (needs a trained model in models/)."""

import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    tmp = tmp_path_factory.mktemp("state")
    # Keep the test's uploads / database away from the real ones.
    import src.config as cfg

    monkeypatch_module.setattr(cfg, "DB_PATH", tmp / "test.db")
    import api.storage as storage

    monkeypatch_module.setattr(storage, "DB_PATH", tmp / "test.db")
    from api import main

    with TestClient(main.app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def sample(cls):
    return sorted((SAMPLES / cls).glob("*.png"))[0]


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["model_loaded"] and r["uptime_seconds"] >= 0


@pytest.mark.parametrize("cls", ["DR", "No_DR"])
def test_predict(client, cls):
    p = sample(cls)
    r = client.post("/predict", files={"file": (p.name, p.read_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in ("DR", "No_DR")
    assert body["referral"]
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    fb = client.post(f"/predict/{body['prediction_id']}/feedback", json={"true_label": cls})
    assert fb.status_code == 200


def test_predict_rejects_non_image(client):
    r = client.post("/predict", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_stats_and_model(client):
    assert set(client.get("/stats").json()["distributions"]) >= {"bright_lesion", "mean_g", "fov_width", "sharpness"}
    assert client.get("/model").json()["current"]["version"] >= 1


def test_upload_zip_counts_labels(client, monkeypatch, tmp_path):
    from api import main
    from src import model as model_lib

    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(model_lib, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(main, "check_triggers", lambda: False)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(sample("DR"), "DR/a.png")
        zf.write(sample("No_DR"), "no dr/b.png")  # folder names are matched loosely
        zf.writestr("notes.txt", "ignored")
    r = client.post("/upload", files=[("files", ("batch.zip", buf.getvalue(), "application/zip"))])
    assert r.status_code == 200, r.text
    assert r.json()["saved"] == {"No_DR": 1, "DR": 1}
    assert r.json()["skipped_count"] == 1

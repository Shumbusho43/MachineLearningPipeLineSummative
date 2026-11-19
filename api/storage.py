"""Small SQLite store for production monitoring: predictions, user feedback, evaluations and retrain runs."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager

from src.config import CLASS_NAMES, DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    filename TEXT,
    label TEXT NOT NULL,
    prob_positive REAL NOT NULL,      -- P(DR)
    latency_ms REAL,
    model_version INTEGER,
    container TEXT,
    true_label TEXT
);
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    model_version INTEGER,
    source TEXT,
    metrics TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS retrains (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    trigger TEXT,
    result TEXT NOT NULL
);
"""


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as c:
        c.executescript(SCHEMA)


def log_prediction(pid: str, filename: str, result: dict, model_version, container: str) -> None:
    try:
        with connect() as c:
            c.execute(
                "INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,NULL)",
                (
                    pid,
                    time.time(),
                    filename,
                    result["label"],
                    result["probabilities"][CLASS_NAMES[1]],
                    result.get("latency_ms"),
                    model_version,
                    container,
                ),
            )
    except sqlite3.Error as exc:  # monitoring must never break serving
        print(f"prediction log failed: {exc}")


def set_feedback(pid: str, true_label: str) -> bool:
    with connect() as c:
        cur = c.execute("UPDATE predictions SET true_label=? WHERE id=?", (true_label, pid))
        return cur.rowcount > 0


def get_prediction(pid: str):
    with connect() as c:
        row = c.execute("SELECT * FROM predictions WHERE id=?", (pid,)).fetchone()
        return dict(row) if row else None


def production_summary(window_seconds: int = 3600) -> dict:
    now = time.time()
    with connect() as c:
        total = c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        recent = c.execute(
            "SELECT label, latency_ms, ts, container FROM predictions WHERE ts>? ORDER BY ts", (now - window_seconds,)
        ).fetchall()
        fb = c.execute(
            "SELECT label, true_label, model_version FROM predictions WHERE true_label IS NOT NULL ORDER BY ts DESC LIMIT 200"
        ).fetchall()
        last = c.execute(
            "SELECT id, ts, filename, label, prob_positive, latency_ms, model_version, container, true_label "
            "FROM predictions ORDER BY ts DESC LIMIT 15"
        ).fetchall()

    lat = sorted(r["latency_ms"] for r in recent if r["latency_ms"] is not None)

    def pct(q):
        return round(lat[min(len(lat) - 1, int(q * len(lat)))], 2) if lat else None

    per_minute: dict[int, int] = {}
    for r in recent:
        minute = int(r["ts"] // 60 * 60)
        per_minute[minute] = per_minute.get(minute, 0) + 1

    containers: dict[str, int] = {}
    for r in recent:
        containers[r["container"]] = containers.get(r["container"], 0) + 1

    correct = sum(1 for r in fb if r["label"] == r["true_label"])
    return {
        "total_predictions": total,
        "window_seconds": window_seconds,
        "window_predictions": len(recent),
        "label_counts": {lab: sum(1 for r in recent if r["label"] == lab) for lab in CLASS_NAMES},
        "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "p99": pct(0.99), "max": lat[-1] if lat else None},
        "per_minute": [{"ts": k, "count": v} for k, v in sorted(per_minute.items())],
        "by_container": containers,
        "feedback": {
            "n": len(fb),
            "correct": correct,
            "accuracy": round(correct / len(fb), 4) if fb else None,
        },
        "recent": [dict(r) for r in last],
    }


def recent_feedback_accuracy(n: int = 50):
    with connect() as c:
        rows = c.execute(
            "SELECT label, true_label FROM predictions WHERE true_label IS NOT NULL ORDER BY ts DESC LIMIT ?", (n,)
        ).fetchall()
    if len(rows) < n:
        return None
    return sum(r["label"] == r["true_label"] for r in rows) / len(rows)


def log_evaluation(model_version, source: str, metrics: dict) -> None:
    with connect() as c:
        c.execute(
            "INSERT INTO evaluations (ts, model_version, source, metrics) VALUES (?,?,?,?)",
            (time.time(), model_version, source, json.dumps(metrics)),
        )


def list_evaluations(limit: int = 20) -> list[dict]:
    with connect() as c:
        rows = c.execute("SELECT * FROM evaluations ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
    return [{**dict(r), "metrics": json.loads(r["metrics"])} for r in rows]


def log_retrain(trigger: str, result: dict) -> None:
    with connect() as c:
        c.execute("INSERT INTO retrains (ts, trigger, result) VALUES (?,?,?)", (time.time(), trigger, json.dumps(result)))


def list_retrains(limit: int = 20) -> list[dict]:
    with connect() as c:
        rows = c.execute("SELECT * FROM retrains ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
    return [{**dict(r), "result": json.loads(r["result"])} for r in rows]

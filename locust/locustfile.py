"""Flood the prediction endpoint with real fundus photographs.

    locust -f locust/locustfile.py --host http://localhost:8080            # web UI on :8089
    locust -f locust/locustfile.py --host http://localhost:8080 --headless -u 100 -r 20 -t 60s --csv locust/results/run
"""

import random
from pathlib import Path

from locust import HttpUser, between, task

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
IMAGES = [(p.name, p.read_bytes()) for p in sorted(SAMPLES.glob("*/*.png"))]


class ClinicUser(HttpUser):
    """A diabetes clinic camera that uploads one retina photo at a time and occasionally checks the service."""

    wait_time = between(0.5, 1.5)

    @task(10)
    def predict(self):
        name, data = random.choice(IMAGES)
        with self.client.post("/predict", files={"file": (name, data, "image/png")}, name="/predict", catch_response=True) as r:
            if r.status_code != 200 or "label" not in r.text:
                r.failure(f"bad response {r.status_code}")

    @task(1)
    def health(self):
        self.client.get("/health", name="/health")

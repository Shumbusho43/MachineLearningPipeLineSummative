#!/usr/bin/env bash
# Run the same Locust load against 1, 2 and 4 API containers and summarise latency.
# Usage: bash locust/run_benchmark.sh [users] [duration]
set -euo pipefail
cd "$(dirname "$0")/.."
USERS=${1:-100}
DURATION=${2:-60s}
LOCUST=${LOCUST:-.venv/bin/locust}

docker compose build api
for N in 1 2 4; do
  echo "=== $N container(s) ==="
  docker compose up -d --scale api=$N
  # Wait until every replica has loaded TensorFlow and the model (Docker health check), then restart nginx
  # so it resolves all replica IPs.
  until [ "$(docker compose ps api --format '{{.Health}}' | grep -c '^healthy$')" -ge "$N" ]; do sleep 3; done
  docker compose restart lb >/dev/null
  until curl -sf localhost:8080/health >/dev/null; do sleep 2; done
  sleep 3
  for _ in $(seq 1 20); do curl -sf localhost:8080/health >/dev/null; done   # warm every replica
  $LOCUST -f locust/locustfile.py --host http://localhost:8080 --headless \
    -u "$USERS" -r 20 -t "$DURATION" --only-summary \
    --csv "locust/results/c${N}_u${USERS}" --html "locust/results/c${N}_u${USERS}.html" \
    || echo "locust reported failed requests for $N container(s)"   # keep going; failures are in the CSV
done
.venv/bin/python locust/summarize.py

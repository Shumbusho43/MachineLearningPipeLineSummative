"""Turn Locust CSV output into a Markdown table and a chart (locust/results/summary.md, latency.png)."""

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).parent / "results"
rows = []
for f in sorted(RESULTS.glob("c*_u*_stats.csv")):
    m = re.match(r"c(\d+)_u(\d+)_stats", f.stem)
    for r in csv.DictReader(f.open()):
        if r["Name"] == "/predict":
            rows.append({
                "containers": int(m.group(1)), "users": int(m.group(2)),
                "requests": int(r["Request Count"]), "failures": int(r["Failure Count"]),
                "rps": float(r["Requests/s"]), "avg": float(r["Average Response Time"]),
                "median": float(r["50%"]), "p95": float(r["95%"]), "p99": float(r["99%"]), "max": float(r["Max Response Time"]),
            })
rows.sort(key=lambda r: (r["users"], r["containers"]))

lines = ["| Containers | Users | Requests | Failures | Req/s | Avg (ms) | Median (ms) | p95 (ms) | p99 (ms) | Max (ms) |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for r in rows:
    lines.append(f"| {r['containers']} | {r['users']} | {r['requests']} | {r['failures']} | {r['rps']:.1f} | {r['avg']:.0f} | "
                 f"{r['median']:.0f} | {r['p95']:.0f} | {r['p99']:.0f} | {r['max']:.0f} |")
(RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

if rows:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for users in sorted({r["users"] for r in rows}):
        sub = [r for r in rows if r["users"] == users]
        x = [r["containers"] for r in sub]
        axes[0].plot(x, [r["median"] for r in sub], "o-", label=f"median, {users} users")
        axes[0].plot(x, [r["p95"] for r in sub], "s--", label=f"p95, {users} users")
        axes[1].plot(x, [r["rps"] for r in sub], "o-", label=f"{users} users")
    axes[0].set(xlabel="API containers", ylabel="response time (ms)", title="/predict latency", xticks=[1, 2, 4])
    axes[1].set(xlabel="API containers", ylabel="requests / second", title="/predict throughput", xticks=[1, 2, 4])
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "latency.png", dpi=120)

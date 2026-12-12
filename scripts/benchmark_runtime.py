"""Measure the real localhost API on public training excerpts; no saved uploads."""

import argparse
import json
import sqlite3
import statistics
import time

import httpx
import psutil

from legal_intelligence.config import Settings

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--backend-pid", type=int, required=True)
args = parser.parse_args()
settings = Settings()
with sqlite3.connect(settings.db_path) as db:
    texts = [
        r[0]
        for r in db.execute(
            "SELECT full_text FROM cases WHERE split='train' AND eligible=1 AND length(full_text)>10000 ORDER BY source_line LIMIT 5"
        )
    ]
process = psutil.Process(args.backend_pid)
rows = []
with httpx.Client(base_url=args.url, timeout=180) as client:
    client.get("/health").raise_for_status()
    for limit in [500, 2500, 10000]:
        for i, text in enumerate(texts):
            start = time.perf_counter()
            response = client.post(
                "/analyze-text", json={"text": text[:limit], "summary_sentences": 5, "top_k": 5}
            )
            response.raise_for_status()
            data = response.json()
            rows.append(
                {
                    "document": i,
                    "characters": limit,
                    "seconds": time.perf_counter() - start,
                    "backend_rss_mib_after_request": process.memory_info().rss / 1048576,
                    "summary_sentences": len(data["summary"]),
                    "prediction_status": data["prediction"]["status"],
                }
            )
            print(limit, i, round(rows[-1]["seconds"], 3), flush=True)
report = {
    "scope": "local API end-to-end analysis on five public train documents at three prefix lengths",
    "samples": len(rows),
    "includes": "HTTP, source parsing, summary, classifier, brief and retrieval; warm running backend",
    "per_request": rows,
    "by_characters": {},
    "memory_note": "RSS after requests for the whole backend process, not peak allocation or per-module memory.",
    "limitations": [
        "Small workload on this machine; not a concurrency, scalability or deployment guarantee."
    ],
}
for limit in [500, 2500, 10000]:
    values = sorted(r["seconds"] for r in rows if r["characters"] == limit)
    report["by_characters"][str(limit)] = {
        "mean_seconds": statistics.mean(values),
        "median_seconds": statistics.median(values),
        "max_seconds": max(values),
        "requests": len(values),
    }
path = settings.artifact_dir / "research/runtime.json"
path.write_text(json.dumps(report, indent=2), encoding="utf8")
print(path)

#!/usr/bin/env python3
"""Performance study harness."""

from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "bench" / "results"
RUNS_CSV = RESULTS_DIR / "runs.csv"
FIELDS = [
    "timestamp", "job", "config_workers", "mode", "master", "run", "wall_seconds",
    "compute_seconds", "status", "app_id", "host", "cpu_count", "params", "error",
]


def spark_submit_binary() -> str:
    from cloudspark.runner import resolve_spark_submit
    from cloudspark.config import get_settings

    return resolve_spark_submit(get_settings())


def run_once(args, job: str, workers: int, run_index: int) -> dict:
    run_id = f"{job}-w{workers}-r{run_index}"
    result_path = RESULTS_DIR / f"result-{run_id}.json"
    output_dir = RESULTS_DIR / f"out-{run_id}"
    if args.mode == "local":
        master = f"local[{workers}]"
    else:
        master = args.master

    command = [
        spark_submit_binary(),
        "--master", master,
        "--name", f"bench-{run_id}",
        "--conf", f"spark.driver.memory={args.driver_memory}",
        "--conf", f"spark.executor.memory={args.executor_memory}",
        "--conf", "spark.executor.cores=1",
        "--conf", f"spark.cores.max={workers}",
        "--conf", f"spark.sql.shuffle.partitions={max(4, workers * 2)}",
    ]
    if args.mode == "cluster":
        command += ["--conf", f"spark.executor.instances={workers}"]
    command += [
        str(PROJECT_ROOT / "cloudspark" / "jobs" / "run_job.py"),
        "--job", job,
        "--input", args.dataset,
        "--input-format", args.format,
        "--output", output_dir.as_uri(),
        "--result", str(result_path),
        "--params", args.params,
    ]

    started = time.time()
    with open(RESULTS_DIR / f"log-{run_id}.txt", "wb") as log:
        log.write(("$ " + " ".join(command) + "\n\n").encode())
        log.flush()
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT))
    wall = round(time.time() - started, 3)

    payload = {}
    if result_path.exists():
        payload = json.loads(result_path.read_text())

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "job": job,
        "config_workers": workers,
        "mode": args.mode,
        "master": master,
        "run": run_index,
        "wall_seconds": wall,
        "compute_seconds": payload.get("wall_seconds", ""),
        "status": payload.get("status", "failed" if completed.returncode else "completed"),
        "app_id": payload.get("app_id", ""),
        "host": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "params": args.params,
        "error": (payload.get("error") or "")[:300],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="dataset path or URI")
    parser.add_argument("--format", default="csv", choices=["csv", "json", "parquet"])
    parser.add_argument("--jobs", default="kmeans,supervised")
    parser.add_argument("--configs", default="1,2,4,8")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--mode", default="local", choices=["local", "cluster"])
    parser.add_argument("--master", default="spark://spark-master:7077")
    parser.add_argument("--driver-memory", default="1g")
    parser.add_argument("--executor-memory", default="1g")
    parser.add_argument("--params", default="{}")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not RUNS_CSV.exists()

    with RUNS_CSV.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        for job in [item.strip() for item in args.jobs.split(",") if item.strip()]:
            for workers in [int(item) for item in args.configs.split(",") if item.strip()]:
                for run_index in range(1, args.runs + 1):
                    print(f"running {job} with {workers} worker(s), run {run_index} ...", flush=True)
                    row = run_once(args, job, workers, run_index)
                    writer.writerow(row)
                    handle.flush()
                    print(f"  {row['status']} in {row['wall_seconds']}s (compute {row['compute_seconds']}s)", flush=True)

    print(f"runs written to {RUNS_CSV}")
    print("now run: python bench/analyze.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

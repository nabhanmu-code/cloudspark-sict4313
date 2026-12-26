#!/usr/bin/env python3
"""Summarise the benchmark runs: mean / median, speedup, efficiency, chart."""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "bench" / "results"
RUNS_CSV = RESULTS_DIR / "runs.csv"


def load_rows():
    if not RUNS_CSV.exists():
        raise SystemExit(f"{RUNS_CSV} not found - run bench/run_bench.py first")
    with RUNS_CSV.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if row["status"] == "completed"]


def summarise(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["job"], int(row["config_workers"]))].append(float(row["compute_seconds"] or row["wall_seconds"]))

    summary = []
    for job in sorted({job for job, _ in grouped}):
        baseline = None
        for workers in sorted(workers for current_job, workers in grouped if current_job == job):
            values = grouped[(job, workers)]
            mean = statistics.mean(values)
            median = statistics.median(values)
            if baseline is None:
                baseline = mean
            speedup = baseline / mean if mean else 0.0
            summary.append(
                {
                    "job": job,
                    "workers": workers,
                    "runs": len(values),
                    "mean_seconds": round(mean, 3),
                    "median_seconds": round(median, 3),
                    "min_seconds": round(min(values), 3),
                    "max_seconds": round(max(values), 3),
                    "speedup": round(speedup, 3),
                    "efficiency": round(speedup / workers, 3),
                }
            )
    return summary


def write_summary(summary):
    path = RESULTS_DIR / "summary.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    return path


def write_table(summary):
    lines = [
        "| Job | Workers | Runs | Mean (s) | Median (s) | Speedup | Efficiency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            f"| {row['job']} | {row['workers']} | {row['runs']} | {row['mean_seconds']} | "
            f"{row['median_seconds']} | {row['speedup']} | {row['efficiency']} |"
        )
    path = RESULTS_DIR / "table.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def plot(summary):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed - skipping the chart")
        return None

    jobs = sorted({row["job"] for row in summary})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for job in jobs:
        points = [row for row in summary if row["job"] == job]
        workers = [row["workers"] for row in points]
        axes[0].plot(workers, [row["mean_seconds"] for row in points], marker="o", label=job)
        axes[1].plot(workers, [row["speedup"] for row in points], marker="o", label=job)
    workers_all = sorted({row["workers"] for row in summary})
    axes[1].plot(workers_all, workers_all, linestyle="--", color="grey", label="ideal")
    axes[0].set_xlabel("worker threads")
    axes[0].set_ylabel("mean runtime (s)")
    axes[0].set_title("Runtime by cluster size")
    axes[1].set_xlabel("worker threads")
    axes[1].set_ylabel("speedup vs 1 worker")
    axes[1].set_title("Speedup and ideal scaling")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    path = RESULTS_DIR / "speedup.png"
    figure.savefig(path, dpi=160)
    return path


def main() -> int:
    rows = load_rows()
    if not rows:
        raise SystemExit("no completed runs in runs.csv")
    summary = summarise(rows)
    print(write_summary(summary))
    print(write_table(summary))
    chart = plot(summary)
    if chart:
        print(chart)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

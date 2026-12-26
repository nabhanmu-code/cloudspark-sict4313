"""SQLite job and dataset registry."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    filename      TEXT NOT NULL,
    fmt           TEXT NOT NULL,
    storage_key   TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL DEFAULT 0,
    rows          INTEGER,
    cols          INTEGER,
    stage         TEXT NOT NULL DEFAULT 'raw',
    parent_id     TEXT,
    notes         TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id            TEXT PRIMARY KEY,
    dataset_id    TEXT,
    job_type      TEXT NOT NULL,
    params        TEXT NOT NULL DEFAULT '{}',
    state         TEXT NOT NULL DEFAULT 'queued',
    submitted_at  TEXT NOT NULL,
    started_at    TEXT,
    finished_at   TEXT,
    duration_s    REAL,
    error         TEXT,
    log_path      TEXT,
    output_key    TEXT,
    metrics       TEXT,
    app_id        TEXT,
    created_by    TEXT
);

CREATE TABLE IF NOT EXISTS job_events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id   TEXT NOT NULL,
    ts       TEXT NOT NULL,
    state    TEXT NOT NULL,
    message  TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state);
CREATE INDEX IF NOT EXISTS idx_jobs_submitted ON jobs(submitted_at);
CREATE INDEX IF NOT EXISTS idx_events_job ON job_events(job_id);
"""

JOB_STATES = ("queued", "running", "completed", "failed")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


class Database:
    """Thread-safe wrapper around a single SQLite file."""

    def __init__(self, path: Path | str):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def _execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, tuple(params))
            self._conn.commit()
            return cur

    def _query(self, sql: str, params: Iterable[Any] = ()) -> list[dict]:
        with self._lock:
            cur = self._conn.execute(sql, tuple(params))
            rows = [dict(row) for row in cur.fetchall()]
        return rows

    def add_dataset(
        self,
        *,
        name: str,
        filename: str,
        fmt: str,
        storage_key: str,
        size_bytes: int,
        rows: int | None = None,
        cols: int | None = None,
        stage: str = "raw",
        parent_id: str | None = None,
        notes: str | None = None,
    ) -> dict:
        dataset_id = new_id("ds")
        self._execute(
            """INSERT INTO datasets
               (id, name, filename, fmt, storage_key, size_bytes, rows, cols, stage, parent_id, notes, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                dataset_id, name, filename, fmt, storage_key, size_bytes,
                rows, cols, stage, parent_id, notes, utcnow(),
            ),
        )
        return self.get_dataset(dataset_id)

    def get_dataset(self, dataset_id: str) -> dict | None:
        rows = self._query("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
        return rows[0] if rows else None

    def list_datasets(self, stage: str | None = None) -> list[dict]:
        if stage:
            return self._query(
                "SELECT * FROM datasets WHERE stage = ? ORDER BY created_at DESC", (stage,)
            )
        return self._query("SELECT * FROM datasets ORDER BY created_at DESC")

    def update_dataset(self, dataset_id: str, **fields: Any) -> None:
        if not fields:
            return
        assignments = ", ".join(f"{key} = ?" for key in fields)
        self._execute(
            f"UPDATE datasets SET {assignments} WHERE id = ?",
            (*fields.values(), dataset_id),
        )

    def delete_dataset(self, dataset_id: str) -> None:
        self._execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))

    def add_job(
        self,
        *,
        job_type: str,
        dataset_id: str | None,
        params: dict,
        created_by: str | None = None,
    ) -> dict:
        job_id = new_id("job")
        submitted = utcnow()
        self._execute(
            """INSERT INTO jobs (id, dataset_id, job_type, params, state, submitted_at, created_by)
               VALUES (?,?,?,?,?,?,?)""",
            (job_id, dataset_id, job_type, json.dumps(params, default=str), "queued", submitted, created_by),
        )
        self.add_event(job_id, "queued", "Job accepted and queued")
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict | None:
        rows = self._query("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if not rows:
            return None
        job = rows[0]
        job["params"] = json.loads(job["params"] or "{}")
        job["metrics"] = json.loads(job["metrics"]) if job["metrics"] else None
        return job

    def list_jobs(self, limit: int = 50, dataset_id: str | None = None) -> list[dict]:
        if dataset_id:
            rows = self._query(
                "SELECT * FROM jobs WHERE dataset_id = ? ORDER BY submitted_at DESC LIMIT ?",
                (dataset_id, limit),
            )
        else:
            rows = self._query("SELECT * FROM jobs ORDER BY submitted_at DESC LIMIT ?", (limit,))
        for job in rows:
            job["params"] = json.loads(job["params"] or "{}")
            job["metrics"] = json.loads(job["metrics"]) if job["metrics"] else None
        return rows

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        if "metrics" in fields and not isinstance(fields["metrics"], str):
            fields["metrics"] = json.dumps(fields["metrics"], default=str)
        if "params" in fields and not isinstance(fields["params"], str):
            fields["params"] = json.dumps(fields["params"], default=str)
        assignments = ", ".join(f"{key} = ?" for key in fields)
        self._execute(f"UPDATE jobs SET {assignments} WHERE id = ?", (*fields.values(), job_id))

    def add_event(self, job_id: str, state: str, message: str = "") -> None:
        self._execute(
            "INSERT INTO job_events (job_id, ts, state, message) VALUES (?,?,?,?)",
            (job_id, utcnow(), state, message),
        )

    def job_events(self, job_id: str) -> list[dict]:
        return self._query(
            "SELECT ts, state, message FROM job_events WHERE job_id = ? ORDER BY id", (job_id,)
        )

    def job_counts(self) -> dict[str, int]:
        rows = self._query("SELECT state, COUNT(*) AS n FROM jobs GROUP BY state")
        counts = {state: 0 for state in JOB_STATES}
        for row in rows:
            counts[row["state"]] = row["n"]
        return counts

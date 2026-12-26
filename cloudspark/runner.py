"""Job submission and tracking."""

from __future__ import annotations

import base64
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import PROJECT_ROOT, Settings
from .db import Database, utcnow
from .jobs import JOB_TYPES
from .spark_session import spark_conf
from .storage import Storage

RUN_JOB_PATH = PROJECT_ROOT / "cloudspark" / "jobs" / "run_job.py"



def resolve_spark_submit(settings: Settings) -> str:
    """Find the correct spark-submit launcher for the current operating system."""

    configured = settings.spark_submit

    if os.name == "nt":
        # Prefer the Windows batch launcher shipped with the installed PySpark.
        try:
            import pyspark

            candidate = Path(pyspark.__file__).parent / "bin" / "spark-submit.cmd"
            if candidate.is_file():
                return str(candidate)
        except ImportError:
            pass

        found = shutil.which("spark-submit.cmd")
        if found:
            return found

        # Preserve an explicitly configured executable as a final fallback.
        return configured

    if os.path.sep in configured:
        return configured

    found = shutil.which(configured)
    if found:
        return found

    try:
        import pyspark

        candidate = Path(pyspark.__file__).parent / "bin" / "spark-submit"
        if candidate.is_file():
            return str(candidate)
    except ImportError:
        pass

    return configured


class JobRunner:
    """Submits Spark jobs and keeps their registry entries up to date."""

    def __init__(self, settings: Settings, storage: Storage, db: Database):
        self.settings = settings
        self.storage = storage
        self.db = db
        self.spark_submit = resolve_spark_submit(settings)
        self._pool = ThreadPoolExecutor(
            max_workers=settings.max_concurrent_jobs, thread_name_prefix="cloudspark-job"
        )
        self._lock = threading.Lock()

    def submit(self, job_type: str, dataset_id: str | None, params: dict | None = None,
               created_by: str = "web") -> dict:
        if job_type not in JOB_TYPES:
            raise ValueError(f"unknown job type: {job_type}")
        dataset = self.db.get_dataset(dataset_id) if dataset_id else None
        if dataset is None:
            raise ValueError("a dataset is required for this job")

        params = dict(params or {})
        params.setdefault("size_bytes", dataset.get("size_bytes") or 0)
        job = self.db.add_job(
            job_type=job_type, dataset_id=dataset["id"], params=params, created_by=created_by
        )
        self._pool.submit(self._run_job, job["id"])
        return job

    def wait(self, job_id: str, timeout: float | None = None) -> dict | None:
        """Block until a job leaves the queued/running states (used by tests)."""

        deadline = time.time() + timeout if timeout else None
        while True:
            job = self.db.get_job(job_id)
            if job and job["state"] in ("completed", "failed"):
                return job
            if deadline and time.time() > deadline:
                return job
            time.sleep(0.5)

    def _run_job(self, job_id: str) -> None:
        job = self.db.get_job(job_id)
        if job is None:
            return
        dataset = self.db.get_dataset(job["dataset_id"]) if job["dataset_id"] else None
        if dataset is None:
            self._fail(job_id, "dataset not found")
            return

        output_base = f"jobs/{job_id}"
        data_key = f"{output_base}/prepared" if job["job_type"] == "prep" else output_base
        result_path = self.settings.log_dir / f"{job_id}.result.json"
        log_path = self.settings.log_dir / f"{job_id}.log"

        command = self._build_command(job, dataset, data_key, result_path)
        started_at = utcnow()
        started_monotonic = time.time()
        self.db.update_job(
            job_id,
            state="running",
            started_at=started_at,
            log_path=str(log_path),
            output_key=output_base,
        )
        self.db.add_event(
            job_id,
            "running",
            f"spark-submit {self.settings.spark_master} ({job['job_type']} on {dataset['name']})",
        )

        timed_out = False
        exit_code = None
        try:
            with log_path.open("wb") as log_handle:
                log_handle.write(("$ " + " ".join(command) + "\n\n").encode("utf-8"))
                log_handle.flush()

                if os.name == "nt":
                    # .cmd files must be invoked through cmd.exe on Windows.
                    launch_command = subprocess.list2cmdline(command)
                    process = subprocess.Popen(
                        launch_command,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                        cwd=str(PROJECT_ROOT),
                        env=self._environment(),
                        shell=True,
                    )
                else:
                    process = subprocess.Popen(
                        command,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                        cwd=str(PROJECT_ROOT),
                        env=self._environment(),
                        start_new_session=True,
                    )

                try:
                    exit_code = process.wait(timeout=self.settings.job_timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    self._terminate(process)
                    exit_code = process.returncode
        except FileNotFoundError:
            self._fail(job_id, f"spark-submit not found: {self.spark_submit}")
            return
        except Exception as exc:  # noqa: BLE001 - record any launch failure
            self._fail(job_id, f"could not launch the Spark job: {exc}")
            return

        duration = round(time.time() - started_monotonic, 3)
        payload = self._read_result(result_path)
        finished_at = utcnow()

        if timed_out:
            self.db.update_job(
                job_id,
                state="failed",
                finished_at=finished_at,
                duration_s=duration,
                error=f"job exceeded the {self.settings.job_timeout_seconds}s timeout",
                metrics=payload,
            )
            self.db.add_event(job_id, "failed", "timeout")
            return

        if exit_code != 0 or payload.get("status") != "completed":
            error = payload.get("error") or self._log_tail(log_path)
            self.db.update_job(
                job_id,
                state="failed",
                finished_at=finished_at,
                duration_s=duration,
                error=error,
                metrics=payload,
                app_id=payload.get("app_id"),
            )
            self.db.add_event(job_id, "failed", (error or "")[:400])
            return

        self.db.update_job(
            job_id,
            state="completed",
            finished_at=finished_at,
            duration_s=duration,
            metrics=payload,
            app_id=payload.get("app_id"),
        )
        self.db.add_event(
            job_id,
            "completed",
            f"finished in {duration:.1f}s on {payload.get('spark_master', self.settings.spark_master)}",
        )
        self._after_success(job, dataset, payload, output_base)

    def _build_command(self, job: dict, dataset: dict, data_key: str, result_path: Path) -> list[str]:
        command = [
            self.spark_submit,
            "--master",
            self.settings.spark_master,
            "--name",
            f"cloudspark-{job['job_type']}-{job['id']}",
            "--conf",
            f"spark.driver.memory={self.settings.spark_driver_memory}",
            "--conf",
            f"spark.executor.memory={self.settings.spark_executor_memory}",
            "--conf",
            f"spark.executor.cores={self.settings.spark_executor_cores}",
        ]
        for key, value in spark_conf(self.settings).items():
            command += ["--conf", f"{key}={value}"]
        py_files = os.environ.get("CLOUDSPARK_PY_FILES", "").strip()
        if py_files:
            command += ["--py-files", py_files]

        command += [
            str(RUN_JOB_PATH),
            "--job",
            job["job_type"],
            "--input",
            self.storage.spark_uri(dataset["storage_key"]),
            "--input-format",
            dataset["fmt"],
            "--output",
            self.storage.spark_uri(data_key),
            "--result",
            str(result_path),
            "--result-key",
            f"{job['output_key'] or 'jobs/' + job['id']}/result.json",
             "--params-base64",
            base64.b64encode(
                json.dumps(job["params"], default=str).encode("utf-8")
            ).decode("ascii"),
            "--dataset-id",
            dataset["id"],
        ]
        return command

    def _environment(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PYSPARK_PYTHON"] = sys.executable
        env["PYSPARK_DRIVER_PYTHON"] = sys.executable
        env["PYTHONPATH"] = os.pathsep.join(
            [str(PROJECT_ROOT), env.get("PYTHONPATH", "")]
        ).strip(os.pathsep)
        spark_bin = str(Path(self.spark_submit).parent)
        env["PATH"] = os.pathsep.join([spark_bin, env.get("PATH", "")])
        return env

    @staticmethod
    def _terminate(process: subprocess.Popen) -> None:
        if os.name == "nt":
            try:
                process.terminate()
                process.wait(timeout=15)
            except Exception:  # noqa: BLE001
                try:
                    process.kill()
                except Exception:  # noqa: BLE001
                    pass
            return

        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            process.wait(timeout=15)
        except Exception:  # noqa: BLE001 - escalate to SIGKILL
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass


    @staticmethod
    def _read_result(path: Path) -> dict:
        try:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception:  # noqa: BLE001 - a missing result file is a failure
            return {}

    @staticmethod
    def _log_tail(path: Path, lines: int = 15) -> str:
        try:
            content = path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(content[-lines:])
        except Exception:  # noqa: BLE001
            return ""

    def _fail(self, job_id: str, message: str) -> None:
        self.db.update_job(job_id, state="failed", finished_at=utcnow(), error=message)
        self.db.add_event(job_id, "failed", message[:400])

    def _after_success(self, job: dict, dataset: dict, payload: dict, output_base: str) -> None:
        metrics = payload.get("metrics") or {}
        if job["job_type"] == "profile":
            self.db.update_dataset(
                dataset["id"],
                rows=metrics.get("rows"),
                cols=metrics.get("columns"),
            )
        elif job["job_type"] == "prep":
            prepared_key = f"{output_base}/prepared"
            try:
                size = self.storage.size(prepared_key)
            except Exception:  # noqa: BLE001
                size = 0
            self.db.add_dataset(
                name=f"{dataset['name']} (prepared)",
                filename="prepared.parquet",
                fmt="parquet",
                storage_key=prepared_key,
                size_bytes=size,
                rows=metrics.get("rows_out"),
                cols=len(metrics.get("dtypes") or {}) or None,
                stage="prepared",
                parent_id=dataset["id"],
                notes=f"prepared by job {job['id']}",
            )

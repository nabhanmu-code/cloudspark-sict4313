"""Flask web application: upload, prepare, submit, track, download."""

from __future__ import annotations

import io
import json
import tempfile
import zipfile
from pathlib import Path

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from . import __version__
from .config import Settings, get_settings
from .db import Database
from .jobs import ANALYTICS_JOBS, JOB_TYPES
from .jobs.prep import DEFAULT_OPS, OP_LABELS
from .runner import JobRunner
from .storage import build_storage
from .validate import ValidationError, validate

EXTENSIONS = {"csv": "csv", "json": "json", "parquet": "parquet"}


def create_app(settings: Settings | None = None) -> Flask:
    settings = settings or get_settings()
    app = Flask(__name__, template_folder=str(Path(__file__).parent.parent / "templates"),
                static_folder=str(Path(__file__).parent.parent / "static"))
    app.secret_key = settings.secret_key
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024

    storage = build_storage(settings)
    db = Database(settings.db_path)
    runner = JobRunner(settings, storage, db)

    app.extensions["cloudspark"] = {"settings": settings, "storage": storage, "db": db, "runner": runner}

    @app.context_processor
    def inject_globals():
        return {
            "storage_backend": settings.storage_backend,
            "spark_master": settings.spark_master,
            "version": __version__,
        }

    @app.get("/")
    def index():
        datasets = db.list_datasets()
        jobs = db.list_jobs(limit=12)
        return render_template(
            "index.html",
            datasets=datasets,
            jobs=jobs,
            counts=db.job_counts(),
            storage_backend=settings.storage_backend,
            spark_master=settings.spark_master,
            version=__version__,
        )

    @app.post("/datasets/upload")
    def upload_dataset():
        uploaded = request.files.get("file")
        if uploaded is None or uploaded.filename == "":
            flash("Choose a CSV, JSON or Parquet file first.", "error")
            return redirect(url_for("index"))

        name = (request.form.get("name") or Path(uploaded.filename).stem).strip()
        suffix = Path(uploaded.filename).suffix.lower().lstrip(".")
        fmt = EXTENSIONS.get(suffix)
        if fmt is None:
            flash("Unsupported file type. Upload CSV, JSON or Parquet.", "error")
            return redirect(url_for("index"))

        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = Path(tmpdir) / uploaded.filename
            uploaded.save(local_path)
            try:
                info = validate(local_path, uploaded.filename, settings.max_upload_mb)
            except ValidationError as exc:
                flash(str(exc), "error")
                return redirect(url_for("index"))

            dataset = db.add_dataset(
                name=name or uploaded.filename,
                filename=uploaded.filename,
                fmt=info["format"],
                storage_key="pending",
                size_bytes=info["size_bytes"],
                rows=info.get("rows_estimate"),
                cols=len(info.get("columns") or []),
                notes=f"uploaded from {uploaded.filename}",
            )
            key = f"datasets/{dataset['id']}/raw.{info['format']}"
            size = storage.save_file(local_path, key)
            db.update_dataset(dataset["id"], storage_key=key, size_bytes=size)

        flash(
            f"Uploaded {uploaded.filename} ({info['format']}, {len(info.get('columns') or [])} columns). "
            "Profiling started.",
            "success",
        )
        runner.submit("profile", dataset["id"], {"size_bytes": size})
        return redirect(url_for("dataset_detail", dataset_id=dataset["id"]))

    @app.get("/datasets/<dataset_id>")
    def dataset_detail(dataset_id: str):
        dataset = db.get_dataset(dataset_id)
        if dataset is None:
            abort(404)
        jobs = db.list_jobs(limit=50, dataset_id=dataset_id)
        profile_job = next((job for job in jobs if job["job_type"] == "profile" and job["state"] == "completed"), None)
        return render_template(
            "dataset.html",
            dataset=dataset,
            jobs=jobs,
            profile=profile_job["metrics"] if profile_job else None,
            prep_ops=OP_LABELS,
            default_ops=DEFAULT_OPS,
            analytics=ANALYTICS_JOBS,
            job_types=JOB_TYPES,
        )

    @app.post("/datasets/<dataset_id>/prep")
    def run_prep(dataset_id: str):
        dataset = db.get_dataset(dataset_id)
        if dataset is None:
            abort(404)
        operations = request.form.getlist("operations") or DEFAULT_OPS
        job = runner.submit("prep", dataset_id, {"operations": operations})
        flash(f"Preparation job {job['id']} queued.", "success")
        return redirect(url_for("job_detail", job_id=job["id"]))

    @app.post("/datasets/<dataset_id>/jobs")
    def run_analytics(dataset_id: str):
        dataset = db.get_dataset(dataset_id)
        if dataset is None:
            abort(404)
        job_type = request.form.get("job_type", "")
        if job_type not in ANALYTICS_JOBS:
            flash("Unknown analytics job.", "error")
            return redirect(url_for("dataset_detail", dataset_id=dataset_id))

        params: dict = {}
        if job_type == "kmeans":
            params["k"] = _clamp(request.form.get("k"), 2, 10, 4)
        elif job_type == "fpgrowth":
            params["min_support"] = _clamp(request.form.get("min_support"), 0.001, 0.5, 0.01, float)
            params["min_confidence"] = _clamp(request.form.get("min_confidence"), 0.05, 1.0, 0.3, float)
        elif job_type == "supervised":
            params["max_iter"] = _clamp(request.form.get("max_iter"), 5, 200, 40)
        elif job_type == "timeagg":
            params["top_countries"] = _clamp(request.form.get("top_countries"), 3, 25, 10)

        job = runner.submit(job_type, dataset_id, params)
        flash(f"{JOB_TYPES[job_type]} queued as {job['id']}.", "success")
        return redirect(url_for("job_detail", job_id=job["id"]))

    @app.get("/jobs")
    def jobs_list():
        jobs = db.list_jobs(limit=100)
        return render_template("jobs.html", jobs=jobs, counts=db.job_counts())

    @app.get("/jobs/<job_id>")
    def job_detail(job_id: str):
        job = db.get_job(job_id)
        if job is None:
            abort(404)
        dataset = db.get_dataset(job["dataset_id"]) if job["dataset_id"] else None
        events = db.job_events(job_id)
        log_tail = _read_log_tail(job.get("log_path"))
        outputs = (job.get("metrics") or {}).get("outputs") or {}
        return render_template(
            "job.html",
            job=job,
            dataset=dataset,
            events=events,
            log_tail=log_tail,
            outputs=outputs,
            job_types=JOB_TYPES,
        )

    @app.get("/jobs/<job_id>/log")
    def job_log(job_id: str):
        job = db.get_job(job_id)
        if job is None or not job.get("log_path"):
            abort(404)
        path = Path(job["log_path"])
        if not path.exists():
            abort(404)
        return send_file(path, mimetype="text/plain")

    @app.get("/api/jobs")
    def api_jobs():
        return jsonify(
            {
                "counts": db.job_counts(),
                "jobs": [
                    {
                        "id": job["id"],
                        "job_type": job["job_type"],
                        "state": job["state"],
                        "submitted_at": job["submitted_at"],
                        "duration_s": job["duration_s"],
                    }
                    for job in db.list_jobs(limit=50)
                ],
            }
        )

    @app.get("/api/jobs/<job_id>")
    def api_job(job_id: str):
        job = db.get_job(job_id)
        if job is None:
            abort(404)
        return jsonify(job)

    @app.get("/download/<path:key>")
    def download(key: str):
        """Download one object, or a whole output folder as a zip."""

        if key.startswith("s3a:"):
            key = key[key.index("jobs/"):]
        if storage.exists(key):
            target = Path(tempfile.mkdtemp()) / Path(key).name
            local = storage.fetch_to(key, target)
            return send_file(local, as_attachment=True, download_name=Path(key).name)

        keys = storage.list_keys(key)
        if not keys:
            abort(404)
        buffer = io.BytesIO()
        prefix = key.rstrip("/") + "/"
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for item in keys:
                local = storage.fetch_to(item, Path(tempfile.mkdtemp()) / Path(item).name)
                archive.write(local, arcname=item[len(prefix):] if item.startswith(prefix) else Path(item).name)
        buffer.seek(0)
        return send_file(
            buffer,
            mimetype="application/zip",
            as_attachment=True,
            download_name=f"{Path(key).name or 'outputs'}.zip",
        )

    @app.get("/healthz")
    def healthz():
        return jsonify(
            {
                "status": "ok",
                "version": __version__,
                "storage_backend": settings.storage_backend,
                "spark_master": settings.spark_master,
            }
        )

    @app.errorhandler(413)
    def too_large(_error):
        flash(f"The file is larger than the {settings.max_upload_mb} MB limit.", "error")
        return redirect(url_for("index")), 302

    return app


def _clamp(raw, low, high, default, cast=int):
    try:
        value = cast(raw)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def _read_log_tail(path: str | None, lines: int = 40) -> str:
    if not path:
        return ""
    log_path = Path(path)
    if not log_path.exists():
        return ""
    try:
        content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def main() -> None:
    settings = get_settings()
    application = create_app(settings)
    application.run(host=settings.app_host, port=settings.app_port, threaded=True)


if __name__ == "__main__":
    main()

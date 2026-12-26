"""Environment-driven configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _int(name: str, default: int) -> int:
    try:
        return int(_str(name, str(default)))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    raw = _str(name, "").lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _parse_conf(raw: str) -> dict[str, str]:
    conf: dict[str, str] = {}
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk or "=" not in chunk:
            continue
        key, value = chunk.split("=", 1)
        conf[key.strip()] = value.strip()
    return conf


@dataclass
class Settings:
    """Resolved application settings."""

    # web app
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    secret_key: str = "dev-only-change-me"

    # storage
    storage_backend: str = "local"
    local_storage_dir: Path = PROJECT_ROOT / "data" / "store"
    s3_bucket: str = "cloudspark"
    s3_prefix: str = "cloudspark"
    s3_endpoint_url: str = ""
    s3_region: str = "us-east-1"
    s3_access_key: str = ""
    s3_secret_key: str = ""
    s3_path_style: bool = True

    # spark
    spark_master: str = "local[2]"
    spark_submit: str = "spark-submit"
    spark_driver_memory: str = "1g"
    spark_executor_memory: str = "1g"
    spark_executor_cores: int = 1
    spark_sql_shuffle_partitions: int = 8
    spark_extra_conf: dict[str, str] = field(default_factory=dict)

    # jobs
    max_concurrent_jobs: int = 1
    job_timeout_seconds: int = 3600
    max_upload_mb: int = 512
    log_dir: Path = PROJECT_ROOT / "data" / "logs"
    db_path: Path = PROJECT_ROOT / "data" / "cloudspark.db"

    # derived
    project_root: Path = PROJECT_ROOT

    def ensure_dirs(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.storage_backend == "local":
            self.local_storage_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Read the settings once per process."""

    def _path(name: str, default: Path) -> Path:
        raw = _str(name, str(default))
        path = Path(raw)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    settings = Settings(
        app_host=_str("APP_HOST", "0.0.0.0"),
        app_port=_int("APP_PORT", 8000),
        secret_key=_str("SECRET_KEY", "dev-only-change-me"),
        storage_backend=_str("STORAGE_BACKEND", "local").lower(),
        local_storage_dir=_path("LOCAL_STORAGE_DIR", PROJECT_ROOT / "data" / "store"),
        s3_bucket=_str("S3_BUCKET", "cloudspark"),
        s3_prefix=_str("S3_PREFIX", "cloudspark").strip("/"),
        s3_endpoint_url=_str("S3_ENDPOINT_URL", ""),
        s3_region=_str("S3_REGION", "us-east-1"),
        s3_access_key=_str("S3_ACCESS_KEY_ID", ""),
        s3_secret_key=_str("S3_SECRET_ACCESS_KEY", ""),
        s3_path_style=_bool("S3_PATH_STYLE", True),
        spark_master=_str("SPARK_MASTER", "local[2]"),
        spark_submit=_str("SPARK_SUBMIT", "spark-submit"),
        spark_driver_memory=_str("SPARK_DRIVER_MEMORY", "1g"),
        spark_executor_memory=_str("SPARK_EXECUTOR_MEMORY", "1g"),
        spark_executor_cores=_int("SPARK_EXECUTOR_CORES", 1),
        spark_sql_shuffle_partitions=_int("SPARK_SQL_SHUFFLE_PARTITIONS", 8),
        spark_extra_conf=_parse_conf(_str("SPARK_EXTRA_CONF", "")),
        max_concurrent_jobs=max(1, _int("MAX_CONCURRENT_JOBS", 1)),
        job_timeout_seconds=_int("JOB_TIMEOUT_SECONDS", 3600),
        max_upload_mb=_int("MAX_UPLOAD_MB", 512),
        log_dir=_path("LOG_DIR", PROJECT_ROOT / "data" / "logs"),
        db_path=_path("DB_PATH", PROJECT_ROOT / "data" / "cloudspark.db"),
    )
    settings.ensure_dirs()
    return settings

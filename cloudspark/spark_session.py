"""Spark session factory shared by the web app, the CLI and the benchmark."""

from __future__ import annotations

import os

from .config import Settings


def spark_conf(settings: Settings) -> dict[str, str]:
    """Configuration passed to every Spark application."""

    conf = {
        "spark.sql.shuffle.partitions": str(settings.spark_sql_shuffle_partitions),
        "spark.sql.adaptive.enabled": "true",
        "spark.serializer": "org.apache.spark.serializer.KryoSerializer",
        "spark.ui.showConsoleProgress": "false",
    }

    if settings.storage_backend == "s3":
        conf.update(
            {
                "spark.hadoop.fs.s3a.impl": "org.apache.hadoop.fs.s3a.S3AFileSystem",
                "spark.hadoop.fs.s3a.endpoint": settings.s3_endpoint_url or "s3.amazonaws.com",
                "spark.hadoop.fs.s3a.path.style.access": str(settings.s3_path_style).lower(),
                "spark.hadoop.fs.s3a.connection.ssl.enabled": str(
                    settings.s3_endpoint_url.startswith("https")
                ).lower(),
                "spark.hadoop.fs.s3a.access.key": settings.s3_access_key,
                "spark.hadoop.fs.s3a.secret.key": settings.s3_secret_key,
                "spark.hadoop.fs.s3a.aws.credentials.provider": (
                    "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider"
                    if settings.s3_access_key
                    else "com.amazonaws.auth.DefaultAWSCredentialsProviderChain"
                ),
                "spark.hadoop.fs.s3a.fast.upload": "true",
            }
        )
        # Optional: let Spark resolve the Hadoop AWS connector at submit time.
        packages = os.environ.get("SPARK_S3A_PACKAGES", "").strip()
        if packages:
            conf["spark.jars.packages"] = packages

    conf.update(settings.spark_extra_conf)
    return conf


def build_session(app_name: str, settings: Settings, master: str | None = None):
    """Create (or return) the SparkSession for a job."""

    from pyspark.sql import SparkSession

    builder = SparkSession.builder.appName(app_name)
    if master:
        builder = builder.master(master)
    for key, value in spark_conf(settings).items():
        builder = builder.config(key, value)
    session = builder.getOrCreate()
    session.sparkContext.setLogLevel(os.environ.get("SPARK_LOG_LEVEL", "WARN"))
    return session

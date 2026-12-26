"""Helpers shared by the Spark jobs."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

SUPPORTED_FORMATS = ("csv", "json", "parquet")

COLUMN_ALIASES = {
    "Customer ID": "CustomerID",
    "CustomerID ": "CustomerID",
    "customer_id": "CustomerID",
    "customerid": "CustomerID",
    "Price": "UnitPrice",
    "price": "UnitPrice",
    "unit_price": "UnitPrice",
    "InvoiceDate ": "InvoiceDate",
    "invoice_date": "InvoiceDate",
    "invoice": "InvoiceNo",
    "invoice_no": "InvoiceNo",
    "stock_code": "StockCode",
    "stockcode": "StockCode",
    "description": "Description",
    "quantity": "Quantity",
    "country": "Country",
}


@dataclass
class JobContext:
    """Everything a job needs, assembled by the entry point."""

    spark: SparkSession
    job_type: str
    input_uri: str
    input_format: str
    output_uri: str
    params: dict[str, Any] = field(default_factory=dict)
    dataset_id: str | None = None
    settings: Any = None
    timings: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str, started: float) -> None:
        self.timings[name] = round(time.time() - started, 3)


def read_dataset(spark: SparkSession, uri: str, fmt: str, options: dict | None = None) -> DataFrame:
    """Read a CSV, JSON or Parquet dataset from cloud storage."""

    fmt = (fmt or "").lower()
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"unsupported dataset format: {fmt!r} (expected one of {SUPPORTED_FORMATS})")
    options = options or {}
    reader = spark.read
    for key, value in options.items():
        reader = reader.option(key, value)
    if fmt == "csv":
        reader = (
            reader.option("header", "true")
            .option("inferSchema", "true")
            .option("mode", "PERMISSIVE")
            .option("multiLine", "true")
        )
        return reader.csv(uri)
    if fmt == "json":
        return reader.json(uri)
    return reader.parquet(uri)


def normalize_columns(df: DataFrame) -> DataFrame:
    """Rename common header variants so every dataset has the same schema."""

    for old, new in COLUMN_ALIASES.items():
        if old in df.columns and new not in df.columns:
            df = df.withColumnRenamed(old, new)
    return df


def standardize(df: DataFrame, add_features: bool = True) -> DataFrame:
    """Cast the retail columns to their real types and add derived features."""

    columns = set(df.columns)

    if "InvoiceNo" in columns:
        df = df.withColumn("InvoiceNo", F.trim(F.col("InvoiceNo").cast("string")))
    if "StockCode" in columns:
        df = df.withColumn("StockCode", F.trim(F.col("StockCode").cast("string")))
    if "Country" in columns:
        df = df.withColumn(
            "Country", F.when(F.trim(F.col("Country")) == "", "UNKNOWN").otherwise(F.trim(F.col("Country")))
        )
    if "Description" in columns:
        df = df.withColumn(
            "Description",
            F.when(F.col("Description").isNull() | (F.trim(F.col("Description")) == ""), "UNKNOWN")
            .otherwise(F.trim(F.col("Description"))),
        )
    if "Quantity" in columns:
        df = df.withColumn("Quantity", F.col("Quantity").cast("int"))
    if "UnitPrice" in columns:
        df = df.withColumn("UnitPrice", F.col("UnitPrice").cast("double"))
    if "InvoiceDate" in columns:
        df = df.withColumn("InvoiceDate", F.to_timestamp(F.col("InvoiceDate").cast("string")))
    if "CustomerID" in columns:
        df = df.withColumn(
            "CustomerID",
            F.when(
                F.col("CustomerID").isNull() | (F.trim(F.col("CustomerID").cast("string")) == ""),
                F.lit(None),
            ).otherwise(F.trim(F.col("CustomerID").cast("string"))),
        )

    if add_features and {"Quantity", "UnitPrice"} <= set(df.columns):
        df = df.withColumn("Revenue", F.round(F.col("Quantity") * F.col("UnitPrice"), 4))
        if "InvoiceNo" in df.columns:
            df = df.withColumn(
                "IsCancelled",
                F.when(
                    F.col("InvoiceNo").startswith("C") | (F.col("Quantity") < 0), F.lit(1)
                ).otherwise(F.lit(0)),
            )
        if "InvoiceDate" in df.columns:
            df = (
                df.withColumn("Hour", F.hour("InvoiceDate"))
                .withColumn("DayOfWeek", F.dayofweek("InvoiceDate"))
                .withColumn("Month", F.month("InvoiceDate"))
                .withColumn("YearMonth", F.date_format("InvoiceDate", "yyyy-MM"))
                .withColumn("OrderDate", F.to_date("InvoiceDate"))
            )
        if "Description" in df.columns:
            df = df.withColumn("DescriptionLength", F.length("Description"))
    return df


def positive_lines(df: DataFrame) -> DataFrame:
    """Keep real purchases: positive quantity and price, valid timestamp."""

    condition = F.lit(True)
    if "Quantity" in df.columns:
        condition = condition & (F.col("Quantity") > 0)
    if "UnitPrice" in df.columns:
        condition = condition & (F.col("UnitPrice") > 0)
    if "InvoiceDate" in df.columns:
        condition = condition & F.col("InvoiceDate").isNotNull()
    return df.filter(condition)


def write_parquet(df: DataFrame, uri: str, mode: str = "overwrite") -> None:
    df.write.mode(mode).parquet(uri)


def write_json(payload: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def preview(df: DataFrame, limit: int = 10) -> list[dict]:
    """Small sample of rows for display in the UI."""

    rows = df.limit(limit).toPandas().to_dict(orient="records")
    cleaned = []
    for row in rows:
        cleaned.append({key: (None if _is_nan(value) else value) for key, value in row.items()})
    return cleaned


def _is_nan(value: Any) -> bool:
    try:
        return value != value  # NaN check without importing numpy
    except Exception:
        return False


def human_bytes(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} TB"

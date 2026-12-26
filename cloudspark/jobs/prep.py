"""Data preparation: cleaning operations plus a summary of the result."""

from __future__ import annotations

import time

from pyspark.sql import DataFrame, functions as F

from . import common

DEFAULT_OPS = [
    "cast_types",
    "trim_text",
    "filter_positive",
    "drop_null_customers",
    "dedupe",
    "add_features",
]

OP_LABELS = {
    "cast_types": "Cast columns to their real types",
    "trim_text": "Trim text and fill missing descriptions",
    "filter_positive": "Filter out cancellations, returns and zero prices",
    "drop_null_customers": "Drop rows without a customer id",
    "dedupe": "De-duplicate identical order lines",
    "add_features": "Add derived features (revenue, hour, weekday, month, cancellation flag)",
}


def _dedupe_keys(df: DataFrame) -> list[str]:
    candidates = ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"]
    keys = [c for c in candidates if c in df.columns]
    return keys or df.columns


def apply_operation(df: DataFrame, name: str) -> DataFrame:
    if name == "cast_types":
        return common.standardize(df, add_features=False)
    if name == "trim_text":
        for column in ("InvoiceNo", "StockCode", "Country", "Description"):
            if column in df.columns:
                df = df.withColumn(column, F.trim(F.col(column).cast("string")))
        if "Description" in df.columns:
            df = df.withColumn(
                "Description",
                F.when(F.col("Description").isNull() | (F.col("Description") == ""), "UNKNOWN")
                .otherwise(F.col("Description")),
            )
        if "Country" in df.columns:
            df = df.withColumn(
                "Country",
                F.when(F.col("Country").isNull() | (F.col("Country") == ""), "UNKNOWN")
                .otherwise(F.col("Country")),
            )
        return df
    if name == "filter_positive":
        return common.positive_lines(df)
    if name == "drop_null_customers":
        return df.filter(F.col("CustomerID").isNotNull()) if "CustomerID" in df.columns else df
    if name == "dedupe":
        return df.dropDuplicates(_dedupe_keys(df))
    if name == "add_features":
        return common.standardize(df, add_features=True)
    raise ValueError(f"unknown preparation operation: {name}")


def run(ctx) -> dict:
    spark = ctx.spark
    params = ctx.params or {}
    operations = [op for op in params.get("operations", DEFAULT_OPS) if op in OP_LABELS]
    if not operations:
        raise ValueError("no valid preparation operations were selected")

    started = time.time()
    df = common.normalize_columns(common.read_dataset(spark, ctx.input_uri, ctx.input_format))
    ctx.mark("read", started)

    started = time.time()
    rows_in = df.count()
    ctx.mark("count_input", started)

    steps = []
    current = df
    previous_rows = rows_in
    for name in operations:
        started = time.time()
        current = apply_operation(current, name).cache()
        rows_after = current.count()
        steps.append(
            {
                "operation": name,
                "label": OP_LABELS[name],
                "rows_before": previous_rows,
                "rows_after": rows_after,
                "rows_removed": previous_rows - rows_after,
                "seconds": round(time.time() - started, 3),
            }
        )
        previous_rows = rows_after

    prepared = current
    started = time.time()
    common.write_parquet(prepared, ctx.output_uri)
    ctx.mark("write_output", started)

    started = time.time()
    rows_out = previous_rows
    summary: dict = {"rows_in": rows_in, "rows_out": rows_out, "steps": steps}

    if "CustomerID" in prepared.columns:
        summary["customers"] = int(prepared.select(F.countDistinct("CustomerID")).first()[0])
    if {"InvoiceNo", "Revenue"} <= set(prepared.columns):
        totals = prepared.select(
            F.countDistinct("InvoiceNo").alias("orders"),
            F.round(F.sum("Revenue"), 2).alias("revenue"),
            F.round(F.avg("Revenue"), 4).alias("avg_line_value"),
        ).first()
        summary["orders"] = int(totals["orders"])
        summary["revenue"] = float(totals["revenue"] or 0)
        summary["avg_line_value"] = float(totals["avg_line_value"] or 0)
    if "InvoiceDate" in prepared.columns:
        span = prepared.select(
            F.min("InvoiceDate").alias("a"), F.max("InvoiceDate").alias("b")
        ).first()
        summary["time_span"] = {"first": str(span["a"]), "last": str(span["b"])}

    null_exprs = [
        F.sum(F.col(c).isNull().cast("int")).alias(f"n_{i}")
        for i, c in enumerate(prepared.columns)
    ]
    nulls = prepared.select(*null_exprs).first()
    summary["null_ratios"] = {
        column: round(float(nulls[f"n_{i}"] or 0) / rows_out, 6) if rows_out else 0.0
        for i, column in enumerate(prepared.columns)
    }
    summary["dtypes"] = dict(prepared.dtypes)
    ctx.mark("summary", started)

    sample = common.preview(prepared, 10)
    prepared.unpersist()

    return {
        "metrics": summary,
        "preview": {"columns": prepared.columns, "rows": sample},
        "outputs": {"prepared": ctx.output_uri},
    }

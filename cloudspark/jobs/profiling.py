"""Dataset profiling: the metrics required by the assignment."""

from __future__ import annotations

import time

from pyspark.sql import functions as F

from . import common

NUMERIC_TYPES = ("tinyint", "smallint", "int", "bigint", "float", "double", "decimal")


def run(ctx) -> dict:
    spark = ctx.spark

    started = time.time()
    df = common.normalize_columns(common.read_dataset(spark, ctx.input_uri, ctx.input_format))
    ctx.mark("read", started)

    started = time.time()
    rows = df.count()
    ctx.mark("count_rows", started)

    columns = df.columns
    dtypes = dict(df.dtypes)

    started = time.time()
    null_exprs = [
        F.sum(F.col(c).isNull().cast("int")).alias(f"n_{i}") for i, c in enumerate(columns)
    ]
    null_values = df.select(*null_exprs).first() if null_exprs else None
    null_counts = (
        {column: int(null_values[f"n_{i}"] or 0) for i, column in enumerate(columns)}
        if null_values is not None
        else {}
    )
    ctx.mark("null_counts", started)

    started = time.time()
    distinct_counts = {}
    for column in columns:
        distinct_counts[column] = int(df.select(F.countDistinct(F.col(column))).first()[0])
    ctx.mark("distinct_counts", started)

    started = time.time()
    numeric_columns = [c for c in columns if any(dtypes[c].startswith(t) for t in NUMERIC_TYPES)]
    numeric_stats: dict[str, dict] = {}
    if numeric_columns:
        aggregates = []
        for column in numeric_columns:
            aggregates.extend(
                [
                    F.min(F.col(column)).alias(f"{column}__min"),
                    F.max(F.col(column)).alias(f"{column}__max"),
                    F.mean(F.col(column)).alias(f"{column}__mean"),
                    F.stddev(F.col(column)).alias(f"{column}__stddev"),
                ]
            )
        row = df.select(*aggregates).first()
        medians = df.approxQuantile(numeric_columns, [0.5], 0.01)
        for index, column in enumerate(numeric_columns):
            numeric_stats[column] = {
                "min": row[f"{column}__min"],
                "max": row[f"{column}__max"],
                "mean": _round(row[f"{column}__mean"]),
                "median": _round(medians[index][0]) if medians[index] else None,
                "stddev": _round(row[f"{column}__stddev"]),
            }
    ctx.mark("numeric_stats", started)

    started = time.time()
    duplicate_rows = rows - df.dropDuplicates().count()
    ctx.mark("duplicates", started)

    time_span = None
    if "InvoiceDate" in columns:
        span = df.select(
            F.min("InvoiceDate").alias("first"), F.max("InvoiceDate").alias("last")
        ).first()
        if span and span["first"]:
            time_span = {"first": str(span["first"]), "last": str(span["last"])}

    started = time.time()
    sample = common.preview(df, 10)
    ctx.mark("preview", started)

    size_bytes = int(ctx.params.get("size_bytes") or 0)

    metrics = {
        "rows": rows,
        "columns": len(columns),
        "column_names": columns,
        "dtypes": dtypes,
        "null_counts": null_counts,
        "null_ratios": {
            column: round(null_counts.get(column, 0) / rows, 6) if rows else 0.0
            for column in columns
        },
        "distinct_counts": distinct_counts,
        "numeric_stats": numeric_stats,
        "duplicate_rows": duplicate_rows,
        "time_span": time_span,
        "size_bytes": size_bytes,
        "size_human": common.human_bytes(size_bytes),
    }

    return {
        "metrics": metrics,
        "preview": {"columns": columns, "rows": sample},
        "outputs": {"profile": f"{ctx.output_uri}/profile.json"},
    }


def _round(value):
    if value is None:
        return None
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None

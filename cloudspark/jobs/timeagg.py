"""Time aggregation job: revenue, orders and seasonality."""

from __future__ import annotations

import time

from pyspark.sql import functions as F

from . import common


def run(ctx) -> dict:
    spark = ctx.spark
    params = ctx.params or {}
    top_countries = int(params.get("top_countries", 10))

    started = time.time()
    df = common.normalize_columns(common.read_dataset(spark, ctx.input_uri, ctx.input_format))
    df = common.standardize(df, add_features=True)
    needed = {"InvoiceDate", "Revenue", "InvoiceNo"}
    if not needed <= set(df.columns):
        raise ValueError(f"the time aggregation job needs the columns {sorted(needed)}")
    df = common.positive_lines(df)
    ctx.mark("read", started)

    started = time.time()
    by_day = (
        df.groupBy("OrderDate")
        .agg(
            F.round(F.sum("Revenue"), 2).alias("revenue"),
            F.countDistinct("InvoiceNo").alias("orders"),
            F.sum("Quantity").alias("units"),
            F.countDistinct("CustomerID").alias("customers"),
        )
        .orderBy("OrderDate")
    )
    by_hour = (
        df.groupBy("Hour")
        .agg(
            F.round(F.sum("Revenue"), 2).alias("revenue"),
            F.countDistinct("InvoiceNo").alias("orders"),
            F.count("*").alias("lines"),
        )
        .orderBy("Hour")
    )
    by_weekday = (
        df.groupBy("DayOfWeek")
        .agg(
            F.round(F.sum("Revenue"), 2).alias("revenue"),
            F.countDistinct("InvoiceNo").alias("orders"),
        )
        .orderBy("DayOfWeek")
    )
    by_month = (
        df.groupBy("YearMonth")
        .agg(
            F.round(F.sum("Revenue"), 2).alias("revenue"),
            F.countDistinct("InvoiceNo").alias("orders"),
            F.countDistinct("CustomerID").alias("customers"),
        )
        .orderBy("YearMonth")
    )
    by_country = (
        df.groupBy("Country")
        .agg(
            F.round(F.sum("Revenue"), 2).alias("revenue"),
            F.countDistinct("InvoiceNo").alias("orders"),
        )
        .orderBy(F.desc("revenue"))
        .limit(top_countries)
    )
    ctx.mark("aggregate", started)

    started = time.time()
    daily = by_day.collect()
    hourly = by_hour.collect()
    weekly = by_weekday.collect()
    monthly = by_month.collect()
    countries = by_country.collect()
    ctx.mark("collect", started)

    started = time.time()
    common.write_parquet(by_day, f"{ctx.output_uri}/by_day")
    common.write_parquet(by_hour, f"{ctx.output_uri}/by_hour")
    common.write_parquet(by_weekday, f"{ctx.output_uri}/by_weekday")
    common.write_parquet(by_month, f"{ctx.output_uri}/by_month")
    common.write_parquet(by_country, f"{ctx.output_uri}/by_country")
    ctx.mark("write", started)

    total_revenue = round(sum(float(row["revenue"] or 0) for row in monthly), 2)
    peak_day = max(daily, key=lambda row: float(row["revenue"] or 0)) if daily else None
    peak_hour = max(hourly, key=lambda row: float(row["revenue"] or 0)) if hourly else None
    monthly_series = [
        {"month": row["YearMonth"], "revenue": float(row["revenue"] or 0), "orders": int(row["orders"])}
        for row in monthly
    ]
    growth = None
    if len(monthly_series) >= 2 and monthly_series[0]["revenue"]:
        first, last = monthly_series[0]["revenue"], monthly_series[-1]["revenue"]
        growth = round((last - first) / first, 4)

    metrics = {
        "algorithm": "Spark SQL aggregation",
        "days": len(daily),
        "months": len(monthly),
        "total_revenue": total_revenue,
        "total_orders": int(sum(int(row["orders"]) for row in monthly)),
        "peak_day": {"date": str(peak_day["OrderDate"]), "revenue": float(peak_day["revenue"])} if peak_day else None,
        "peak_hour": {"hour": int(peak_hour["Hour"]), "revenue": float(peak_hour["revenue"])} if peak_hour else None,
        "first_month_growth": growth,
        "monthly_series": monthly_series,
        "hourly_series": [
            {"hour": int(row["Hour"]), "revenue": float(row["revenue"] or 0), "lines": int(row["lines"])}
            for row in hourly
        ],
        "weekday_series": [
            {"weekday": int(row["DayOfWeek"]), "revenue": float(row["revenue"] or 0), "orders": int(row["orders"])}
            for row in weekly
        ],
        "top_countries": [
            {"country": row["Country"], "revenue": float(row["revenue"] or 0), "orders": int(row["orders"])}
            for row in countries
        ],
        "daily_series": [
            {"date": str(row["OrderDate"]), "revenue": float(row["revenue"] or 0), "orders": int(row["orders"])}
            for row in daily
        ],
    }

    return {
        "metrics": metrics,
        "preview": {
            "columns": ["date", "revenue", "orders"],
            "rows": metrics["daily_series"][-10:],
        },
        "outputs": {
            "by_day": f"{ctx.output_uri}/by_day",
            "by_hour": f"{ctx.output_uri}/by_hour",
            "by_weekday": f"{ctx.output_uri}/by_weekday",
            "by_month": f"{ctx.output_uri}/by_month",
            "by_country": f"{ctx.output_uri}/by_country",
        },
    }

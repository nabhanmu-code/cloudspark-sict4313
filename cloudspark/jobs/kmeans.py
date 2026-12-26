"""Unsupervised learning job: K-Means customer segmentation on RFM features."""

from __future__ import annotations

import time

from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

from . import common

FEATURES = ["Recency", "Frequency", "Monetary", "Lines"]


def run(ctx) -> dict:
    spark = ctx.spark
    params = ctx.params or {}
    k = int(params.get("k", 4))
    seed = int(params.get("seed", 42))
    max_iter = int(params.get("max_iter", 40))

    started = time.time()
    df = common.normalize_columns(common.read_dataset(spark, ctx.input_uri, ctx.input_format))
    df = common.standardize(df, add_features=True)
    if "CustomerID" not in df.columns:
        raise ValueError("the K-Means job needs a CustomerID column")
    df = common.positive_lines(df).filter(F.col("CustomerID").isNotNull())
    ctx.mark("read", started)

    started = time.time()
    snapshot = df.select(F.max("InvoiceDate")).first()[0]
    rfm = (
        df.groupBy("CustomerID")
        .agg(
            F.datediff(F.lit(snapshot), F.max("InvoiceDate")).alias("Recency"),
            F.countDistinct("InvoiceNo").alias("Frequency"),
            F.round(F.sum("Revenue"), 2).alias("Monetary"),
            F.count("*").alias("Lines"),
        )
        .na.drop(subset=FEATURES)
    )
    customer_count = rfm.count()
    ctx.mark("aggregate", started)

    started = time.time()
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
    scaler = StandardScaler(
        inputCol="raw_features", outputCol="features", withMean=True, withStd=True
    )
    assembled = assembler.transform(rfm)
    scaled = scaler.fit(assembled).transform(assembled)
    kmeans = KMeans(featuresCol="features", k=k, seed=seed, maxIter=max_iter, predictionCol="Cluster")
    model = kmeans.fit(scaled)
    clustered = model.transform(scaled)
    ctx.mark("cluster", started)

    started = time.time()
    sample = clustered.sample(fraction=min(1.0, 20000.0 / max(customer_count, 1)), seed=seed)
    silhouette = ClusteringEvaluator(featuresCol="features", predictionCol="Cluster").evaluate(sample)

    profile = (
        clustered.groupBy("Cluster")
        .agg(
            F.count("*").alias("customers"),
            F.round(F.avg("Recency"), 1).alias("avg_recency_days"),
            F.round(F.avg("Frequency"), 1).alias("avg_orders"),
            F.round(F.avg("Monetary"), 2).alias("avg_monetary"),
            F.round(F.sum("Monetary"), 2).alias("total_monetary"),
            F.round(F.avg("Lines"), 1).alias("avg_lines"),
        )
        .orderBy("Cluster")
        .collect()
    )
    clusters = []
    for row in profile:
        clusters.append(
            {
                "cluster": int(row["Cluster"]),
                "customers": int(row["customers"]),
                "share": round(row["customers"] / customer_count, 4) if customer_count else 0.0,
                "avg_recency_days": row["avg_recency_days"],
                "avg_orders": row["avg_orders"],
                "avg_monetary": row["avg_monetary"],
                "total_monetary": row["total_monetary"],
                "avg_lines": row["avg_lines"],
            }
        )

    centers = [
        {
            "cluster": index,
            "scaled_center": [round(float(value), 4) for value in list(center)],
        }
        for index, center in enumerate(model.clusterCenters())
    ]
    ctx.mark("profile", started)

    started = time.time()
    assignments = clustered.select(
        "CustomerID",
        "Cluster",
        "Recency",
        "Frequency",
        "Monetary",
        "Lines",
    )
    common.write_parquet(assignments, f"{ctx.output_uri}/assignments")
    ctx.mark("write", started)

    sample_rows = [
        {
            "customer": row["CustomerID"],
            "cluster": int(row["Cluster"]),
            "recency_days": int(row["Recency"]),
            "orders": int(row["Frequency"]),
            "monetary": float(row["Monetary"]),
        }
        for row in assignments.orderBy(F.desc("Monetary")).limit(10).collect()
    ]

    metrics = {
        "algorithm": "KMeans (MLlib) on scaled RFM features",
        "k": k,
        "customers": customer_count,
        "silhouette": round(float(silhouette), 5),
        "clusters": clusters,
        "centers": centers,
        "features": FEATURES,
        "hyperparameters": {"k": k, "seed": seed, "max_iter": max_iter},
        "snapshot_date": str(snapshot),
        "total_monetary": round(sum(item["total_monetary"] or 0 for item in clusters), 2),
    }

    return {
        "metrics": metrics,
        "preview": {"columns": ["customer", "cluster", "recency_days", "orders", "monetary"], "rows": sample_rows},
        "outputs": {"assignments": f"{ctx.output_uri}/assignments"},
    }

"""Supervised learning job: predict whether an order line will be cancelled."""

from __future__ import annotations

import time

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from . import common

FEATURES = [
    "AbsQuantity",
    "UnitPrice",
    "LogPrice",
    "Hour",
    "DayOfWeek",
    "Month",
    "DescriptionLength",
    "IsBulk",
    "CustomerCancelRate",
    "StockCancelRate",
    "CustomerLines",
    "StockLines",
]

FEATURE_LABELS = {
    "AbsQuantity": "Absolute quantity on the line",
    "UnitPrice": "Unit price",
    "LogPrice": "log(1 + unit price)",
    "Hour": "Hour of the order",
    "DayOfWeek": "Weekday of the order",
    "Month": "Month of the order",
    "DescriptionLength": "Length of the product description",
    "IsBulk": "Bulk line (10 units or more)",
    "CustomerCancelRate": "Share of this customer's earlier lines that were cancelled",
    "StockCancelRate": "Share of this product's earlier lines that were cancelled",
    "CustomerLines": "log(1 + number of earlier lines from this customer)",
    "StockLines": "log(1 + number of earlier lines of this product)",
}


def prepare(df):
    """Add the model features. Cancellation signals are removed on purpose."""

    df = df.withColumn("AbsQuantity", F.abs(F.col("Quantity")).cast("double"))
    df = df.withColumn("UnitPrice", F.col("UnitPrice").cast("double"))
    df = df.withColumn("LogPrice", F.log1p(F.col("UnitPrice")))
    df = df.withColumn("Hour", F.coalesce(F.col("Hour"), F.lit(0)).cast("double"))
    df = df.withColumn("DayOfWeek", F.coalesce(F.col("DayOfWeek"), F.lit(0)).cast("double"))
    df = df.withColumn("Month", F.coalesce(F.col("Month"), F.lit(0)).cast("double"))
    df = df.withColumn(
        "DescriptionLength", F.coalesce(F.col("DescriptionLength"), F.lit(0)).cast("double")
    )
    df = df.withColumn("IsBulk", F.when(F.col("AbsQuantity") >= 10, 1.0).otherwise(0.0))
    df = df.withColumn("Label", F.col("IsCancelled").cast("double"))
    return df.select(
        *FEATURES[:8], "Label", "InvoiceNo", "StockCode", "CustomerID", "InvoiceDate", "Revenue"
    )


def add_history_features(train, test):
    """Customer and product cancellation history, learned from the training rows only."""

    customer = train.groupBy("CustomerID").agg(
        F.avg("Label").alias("CustomerCancelRate"),
        F.count("*").alias("CustomerLinesRaw"),
    )
    product = train.groupBy("StockCode").agg(
        F.avg("Label").alias("StockCancelRate"),
        F.count("*").alias("StockLinesRaw"),
    )

    def enrich(frame):
        frame = frame.join(customer, on="CustomerID", how="left").join(product, on="StockCode", how="left")
        return (
            frame.fillna({"CustomerCancelRate": 0.0, "StockCancelRate": 0.0})
            .fillna({"CustomerLinesRaw": 0, "StockLinesRaw": 0})
            .withColumn("CustomerLines", F.log1p(F.col("CustomerLinesRaw").cast("double")))
            .withColumn("StockLines", F.log1p(F.col("StockLinesRaw").cast("double")))
        )

    return enrich(train), enrich(test)


def run(ctx) -> dict:
    spark = ctx.spark
    params = ctx.params or {}
    max_iter = int(params.get("max_iter", 40))
    reg_param = float(params.get("reg_param", 0.01))
    split_seed = int(params.get("seed", 42))
    train_ratio = float(params.get("train_ratio", 0.7))

    started = time.time()
    df = common.normalize_columns(common.read_dataset(spark, ctx.input_uri, ctx.input_format))
    df = common.standardize(df, add_features=True)
    if "IsCancelled" not in df.columns:
        raise ValueError(
            "this dataset has no cancellation flag: the supervised job needs InvoiceNo and Quantity"
        )
    data = prepare(df).na.drop(subset=FEATURES[:8] + ["Label"])
    ctx.mark("prepare", started)

    started = time.time()
    train, test = data.randomSplit([train_ratio, 1 - train_ratio], seed=split_seed)
    train, test = add_history_features(train, test)
    train = train.cache()
    test = test.cache()
    train_rows = train.count()
    test_rows = test.count()
    ctx.mark("split", started)

    started = time.time()
    counts = {int(row["Label"]): row["count"] for row in train.groupBy("Label").count().collect()}
    if len(counts) < 2:
        raise ValueError(
            "the training rows contain only one class (no cancellations). "
            "Run this job on the raw dataset: the preparation step removes cancellations "
            "and zero prices, so a prepared dataset cannot train a cancellation classifier."
        )
    total = sum(counts.values()) or 1
    positive_rate = round(counts.get(1, 0) / total, 6)
    ctx.mark("class_balance", started)

    started = time.time()
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
    scaler = StandardScaler(
        inputCol="raw_features", outputCol="features", withMean=True, withStd=True
    )
    classifier = LogisticRegression(
        featuresCol="features",
        labelCol="Label",
        maxIter=max_iter,
        regParam=reg_param,
        elasticNetParam=0.0,
    )
    pipeline = Pipeline(stages=[assembler, scaler, classifier])
    model = pipeline.fit(train)
    ctx.mark("fit", started)

    started = time.time()
    predictions = model.transform(test).cache()
    predictions.count()

    auc = BinaryClassificationEvaluator(
        labelCol="Label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    ).evaluate(predictions)
    precision_recall_auc = BinaryClassificationEvaluator(
        labelCol="Label", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    ).evaluate(predictions)
    accuracy = MulticlassClassificationEvaluator(
        labelCol="Label", predictionCol="prediction", metricName="accuracy"
    ).evaluate(predictions)

    thresholds = [round(0.05 * step, 2) for step in range(1, 20)]
    scored = predictions.select(
        "Label", vector_to_array("probability")[1].alias("cancellation_probability")
    ).cache()
    operating_points = _threshold_metrics(scored, thresholds)
    best = max(operating_points, key=lambda point: point["f1"])
    default_point = next(
        (point for point in operating_points if abs(point["threshold"] - 0.5) < 1e-9),
        operating_points[-1],
    )

    confusion = [
        {"label": int(row["Label"]), "prediction": int(row["prediction"]), "count": row["count"]}
        for row in predictions.groupBy("Label", "prediction").count().collect()
    ]
    ctx.mark("evaluate", started)

    started = time.time()
    coefficients = model.stages[-1].coefficients.toArray().tolist()
    coefficient_rows = sorted(
        (
            {
                "feature": FEATURE_LABELS.get(name, name),
                "column": name,
                "coefficient": round(value, 5),
            }
            for name, value in zip(FEATURES, coefficients)
        ),
        key=lambda item: abs(item["coefficient"]),
        reverse=True,
    )
    ctx.mark("coefficients", started)

    started = time.time()
    common.write_parquet(
        predictions.select(
            "InvoiceNo",
            "StockCode",
            "Label",
            "prediction",
            F.round(vector_to_array("probability")[1], 6).alias("cancellation_probability"),
            "Revenue",
        ),
        f"{ctx.output_uri}/predictions",
    )
    ctx.mark("write_predictions", started)

    sample = [
        {
            "invoice": row["InvoiceNo"],
            "stock_code": row["StockCode"],
            "actual": int(row["Label"]),
            "predicted": int(row["prediction"]),
            "probability": round(row["cancellation_probability"] or 0.0, 4),
        }
        for row in predictions.select(
            "InvoiceNo",
            "StockCode",
            "Label",
            "prediction",
            F.round(vector_to_array("probability")[1], 6).alias("cancellation_probability"),
        )
        .limit(10)
        .collect()
    ]

    train.unpersist()
    test.unpersist()
    predictions.unpersist()

    metrics = {
        "target": "IsCancelled (invoice cancelled or returned)",
        "algorithm": "LogisticRegression (MLlib)",
        "train_rows": train_rows,
        "test_rows": test_rows,
        "positive_rate": positive_rate,
        "auc_roc": round(auc, 5),
        "auc_pr": round(precision_recall_auc, 5),
        "accuracy": round(accuracy, 5),
        "operating_point": default_point,
        "best_f1_point": best,
        "threshold_sweep": operating_points,
        "confusion_matrix": confusion,
        "coefficients": coefficient_rows,
        "features": FEATURES,
        "hyperparameters": {
            "max_iter": max_iter,
            "reg_param": reg_param,
            "train_ratio": train_ratio,
            "seed": split_seed,
        },
    }

    return {
        "metrics": metrics,
        "preview": {"columns": list(sample[0].keys()) if sample else [], "rows": sample},
        "outputs": {"predictions": f"{ctx.output_uri}/predictions"},
    }


def _threshold_metrics(scored, thresholds):
    """Precision, recall and F1 for every candidate decision threshold."""

    aggregates = []
    for index, _ in enumerate(thresholds):
        aggregates.append(F.lit(0).alias(f"unused_{index}"))
    for index, threshold in enumerate(thresholds):
        predicted = (F.col("cancellation_probability") >= F.lit(threshold)).cast("int")
        aggregates[index] = F.sum(
            ((predicted == 1) & (F.col("Label") == 1)).cast("int")
        ).alias(f"tp_{index}")
        aggregates.append(
            F.sum(((predicted == 1) & (F.col("Label") == 0)).cast("int")).alias(f"fp_{index}")
        )
        aggregates.append(
            F.sum(((predicted == 0) & (F.col("Label") == 1)).cast("int")).alias(f"fn_{index}")
        )
    row = scored.select(*aggregates).first()

    points = []
    for index, threshold in enumerate(thresholds):
        tp = int(row[f"tp_{index}"] or 0)
        fp = int(row[f"fp_{index}"] or 0)
        fn = int(row[f"fn_{index}"] or 0)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        points.append(
            {
                "threshold": threshold,
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": round(precision, 5),
                "recall": round(recall, 5),
                "f1": round(f1, 5),
            }
        )
    return points

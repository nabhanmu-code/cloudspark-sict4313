"""Frequent itemsets job: FP-Growth market basket analysis."""

from __future__ import annotations

import time

from pyspark.ml.fpm import FPGrowth
from pyspark.sql import functions as F

from . import common


def run(ctx) -> dict:
    spark = ctx.spark
    params = ctx.params or {}
    min_support = float(params.get("min_support", 0.01))
    min_confidence = float(params.get("min_confidence", 0.3))
    top_rules = int(params.get("top_rules", 20))

    started = time.time()
    df = common.normalize_columns(common.read_dataset(spark, ctx.input_uri, ctx.input_format))
    df = common.standardize(df, add_features=True)
    if "StockCode" not in df.columns or "InvoiceNo" not in df.columns:
        raise ValueError("the FP-Growth job needs InvoiceNo and StockCode columns")

    # keep real product codes only (services, postage and bank charges are noise)
    products = common.positive_lines(df).filter(F.col("StockCode").rlike("^[0-9]{5}[A-Za-z]?$"))
    baskets = (
        products.groupBy("InvoiceNo")
        .agg(F.collect_set("StockCode").alias("items"))
        .filter(F.size("items") > 1)
    )
    basket_count = baskets.count()
    ctx.mark("baskets", started)

    started = time.time()
    model = FPGrowth(
        itemsCol="items", minSupport=min_support, minConfidence=min_confidence
    ).fit(baskets)
    frequent = model.freqItemsets.cache()
    frequent_count = frequent.count()
    rules = model.associationRules.cache()
    rule_count = rules.count()
    ctx.mark("fit", started)

    started = time.time()
    description_map = {
        row["StockCode"]: row["Description"]
        for row in products.groupBy("StockCode", "Description")
        .count()
        .orderBy(F.desc("count"))
        .dropDuplicates(["StockCode"])
        .select("StockCode", "Description")
        .collect()
    }

    def describe(codes):
        return [f"{code} - {description_map.get(code, 'unknown product')}" for code in codes]

    top = (
        rules.orderBy(F.desc("lift"))
        .limit(top_rules)
        .collect()
    )
    top_rule_rows = [
        {
            "antecedent": list(row["antecedent"]),
            "consequent": list(row["consequent"]),
            "antecedent_names": describe(row["antecedent"]),
            "consequent_names": describe(row["consequent"]),
            "support": round(float(row["support"]), 6),
            "confidence": round(float(row["confidence"]), 4),
            "lift": round(float(row["lift"]), 4),
        }
        for row in top
    ]

    best_single = (
        frequent.filter(F.size("items") == 1)
        .orderBy(F.desc("freq"))
        .limit(10)
        .collect()
    )
    top_products = [
        {
            "stock_code": row["items"][0],
            "description": description_map.get(row["items"][0], "unknown product"),
            "invoices": int(row["freq"]),
            "support": round(int(row["freq"]) / basket_count, 4) if basket_count else 0.0,
        }
        for row in best_single
    ]
    ctx.mark("describe", started)

    started = time.time()
    rules.select(
        "antecedent", "consequent", "support", "confidence", "lift"
    ).write.mode("overwrite").parquet(f"{ctx.output_uri}/rules")
    frequent.select("items", "freq").write.mode("overwrite").parquet(
        f"{ctx.output_uri}/frequent_itemsets"
    )
    ctx.mark("write", started)

    frequent.unpersist()
    rules.unpersist()

    metrics = {
        "algorithm": "FPGrowth (MLlib)",
        "baskets": basket_count,
        "distinct_products": len(description_map),
        "min_support": min_support,
        "min_confidence": min_confidence,
        "frequent_itemsets": frequent_count,
        "rules": rule_count,
        "top_rules": top_rule_rows,
        "top_products": top_products,
        "hyperparameters": {
            "min_support": min_support,
            "min_confidence": min_confidence,
        },
    }

    return {
        "metrics": metrics,
        "preview": {
            "columns": ["antecedent", "consequent", "support", "confidence", "lift"],
            "rows": [
                {
                    "antecedent": ", ".join(row["antecedent"]),
                    "consequent": ", ".join(row["consequent"]),
                    "support": row["support"],
                    "confidence": row["confidence"],
                    "lift": row["lift"],
                }
                for row in top_rule_rows[:10]
            ],
        },
        "outputs": {
            "rules": f"{ctx.output_uri}/rules",
            "frequent_itemsets": f"{ctx.output_uri}/frequent_itemsets",
        },
    }

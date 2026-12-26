"""Spark job implementations."""

JOB_TYPES = {
    "profile": "Dataset profiling (metrics and summary)",
    "prep": "Data preparation (cleaning, features, summary)",
    "supervised": "Supervised learning - cancellation classification",
    "kmeans": "Unsupervised learning - K-Means customer segmentation",
    "fpgrowth": "Frequent itemsets - FP-Growth market basket analysis",
    "timeagg": "Time aggregation - revenue, orders and seasonality",
}

ANALYTICS_JOBS = ("supervised", "kmeans", "fpgrowth", "timeagg")

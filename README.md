# CloudSpark

Course project for Cloud and Distributed Systems (SICT 4313).

A Flask web app that runs PySpark jobs on a dataset. It runs on AWS EC2 and stores data and results in Amazon S3.

## What it does

- upload CSV, JSON or Parquet
- profile and prepare the data
- cancellation classifier (logistic regression)
- K-Means customer segments
- FP-Growth rules
- revenue by time
- job status, history and download of results

## Run

Needs Python 3.11 or newer and Java 17.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python scripts/prepare_dataset.py
    python -m cloudspark.app

Then open http://localhost:8000

For S3 set these before running:

    export STORAGE_BACKEND=s3
    export S3_BUCKET=your-bucket
    export S3_REGION=eu-north-1
    export S3_PATH_STYLE=false
    export SPARK_S3A_PACKAGES="org.apache.hadoop:hadoop-aws:3.3.4,com.amazonaws:aws-java-sdk-bundle:1.12.262"

## Performance test

    python bench/run_bench.py --mode local --configs 1,2,4,8 --runs 3 --jobs kmeans,supervised --dataset data/raw/online_retail_ii.csv --driver-memory 3g
    python bench/analyze.py

Results from our EC2 server (2 vCPU) are in bench/results.

## Dataset

Online Retail II, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/502/online+retail+ii

#!/usr/bin/env bash
# Pre-download the Hadoop AWS connector so Spark can read and write s3a:// paths
# without resolving packages at submit time (useful when the cluster has no
# internet access).
set -euo pipefail
SPARK_HOME="${SPARK_HOME:-$(python3 -c 'import pyspark, os; print(os.path.dirname(pyspark.__file__))')}"
JARS_DIR="${SPARK_HOME}/jars"
mkdir -p "${JARS_DIR}"
echo "resolving hadoop-aws into ${JARS_DIR}"
"${SPARK_HOME}/bin/spark-submit" \
  --packages org.apache.hadoop:hadoop-aws:3.3.4,com.amazonaws:aws-java-sdk-bundle:1.12.262 \
  --conf spark.jars.ivy=/tmp/ivy \
  --class org.apache.spark.deploy.SparkSubmit \
  /dev/null 2>/dev/null || true
find /tmp/ivy -name '*.jar' -exec cp -n {} "${JARS_DIR}/" \;
echo "done - $(ls "${JARS_DIR}" | wc -l) jars in place"

#!/usr/bin/env bash
# Start a local Spark standalone cluster (1 master + N workers) for testing the
# cluster code path without Docker. Useful on a small VM.
#   ./scripts/start_cluster.sh 4      # master + 4 workers
set -euo pipefail
WORKERS="${1:-2}"
SPARK_HOME="${SPARK_HOME:-$(python3 -c 'import pyspark, os; print(os.path.dirname(pyspark.__file__))')}"
export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"
"${SPARK_HOME}/sbin/start-master.sh" --host 127.0.0.1 --port 7077 --webui-port 8080
sleep 3
for index in $(seq 1 "${WORKERS}"); do
  "${SPARK_HOME}/sbin/start-worker.sh" spark://127.0.0.1:7077 --cores 1 --memory 1g
done
echo "master: spark://127.0.0.1:7077  workers: ${WORKERS}"

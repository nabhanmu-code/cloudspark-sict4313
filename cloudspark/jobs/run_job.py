#!/usr/bin/env python3
"""Entry point for a single Spark job."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cloudspark.config import get_settings  # noqa: E402
from cloudspark.jobs import common, fpgrowth, kmeans, prep, profiling, supervised, timeagg  # noqa: E402
from cloudspark.spark_session import build_session  # noqa: E402
from cloudspark.storage import build_storage  # noqa: E402

JOB_MODULES = {
    "profile": profiling,
    "prep": prep,
    "supervised": supervised,
    "kmeans": kmeans,
    "fpgrowth": fpgrowth,
    "timeagg": timeagg,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run one Spark job of the platform")
    parser.add_argument("--job", required=True, choices=sorted(JOB_MODULES))
    parser.add_argument("--input", required=True, help="dataset URI (file:// or s3a://)")
    parser.add_argument("--input-format", default="csv", choices=list(common.SUPPORTED_FORMATS))
    parser.add_argument("--output", required=True, help="output URI prefix for the job results")
    parser.add_argument("--result", required=True, help="local path for the result JSON")
    parser.add_argument("--params", default="{}", help="job parameters as JSON")
    parser.add_argument(
        "--params-base64",
        default=None,
        help="job parameters as base64-encoded JSON",
    )
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--master", default=None, help="optional Spark master override")
    parser.add_argument("--result-key", default=None, help="storage key to upload the result JSON to")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    try:
        if args.params_base64:
            decoded = base64.b64decode(
                args.params_base64,
                validate=True,
            ).decode("utf-8")
            params = json.loads(decoded)
        else:
            params = json.loads(args.params) if args.params else {}

    except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as exc:
        print(f"invalid job parameters: {exc}", file=sys.stderr)
        return 2

    settings = get_settings()
    module = JOB_MODULES[args.job]
    wall_started = time.time()

    payload: dict = {
        "job_type": args.job,
        "dataset_id": args.dataset_id,
        "status": "failed",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

    spark = None
    try:
        spark = build_session(
            f"cloudspark-{args.job}",
            settings,
            master=args.master,
        )

        ctx = common.JobContext(
            spark=spark,
            job_type=args.job,
            input_uri=args.input,
            input_format=args.input_format,
            output_uri=args.output.rstrip("/"),
            params=params,
            dataset_id=args.dataset_id,
            settings=settings,
        )

        result = module.run(ctx)
        payload.update(result)
        payload["status"] = "completed"
        payload["timings"] = ctx.timings

    except Exception as exc:  # noqa: BLE001 - the failure reason belongs in the result
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()
        print(payload["traceback"], file=sys.stderr)

    finally:
        if spark is not None:
            try:
                payload["app_id"] = spark.sparkContext.applicationId
                payload["spark_master"] = spark.sparkContext.master
            except Exception:  # pragma: no cover - session already stopped
                pass

            try:
                spark.stop()
            except Exception:  # pragma: no cover
                pass

        payload["wall_seconds"] = round(time.time() - wall_started, 3)
        payload["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

        with open(args.result, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)

        if args.result_key:
            try:
                build_storage(settings).save_bytes(
                    json.dumps(payload, indent=2, default=str).encode("utf-8"),
                    args.result_key,
                )
            except Exception as exc:  # pragma: no cover - storage is best effort here
                print(
                    f"could not upload result json: {exc}",
                    file=sys.stderr,
                )

    return 0 if payload["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
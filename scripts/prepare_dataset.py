#!/usr/bin/env python3
"""Prepare the public dataset used by the platform."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SOURCE_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
WORKBOOK = "online_retail_II.xlsx"
HEADER = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]


def download(target_dir: Path) -> Path:
    import requests

    target_dir.mkdir(parents=True, exist_ok=True)
    archive = target_dir / "online_retail_ii.zip"
    if archive.exists() and archive.stat().st_size > 1_000_000:
        print(f"using existing download {archive}")
        return archive
    print(f"downloading {SOURCE_URL}")
    with requests.get(SOURCE_URL, stream=True, timeout=120) as response:
        response.raise_for_status()
        with archive.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                handle.write(chunk)
    print(f"saved {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    return archive


def workbook_to_csv(archive: Path, target_dir: Path, limit: int | None = None) -> Path:
    import openpyxl

    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / "online_retail_ii.csv"
    if csv_path.exists() and csv_path.stat().st_size > 1_000_000 and limit is None:
        print(f"using existing CSV {csv_path}")
        return csv_path

    with zipfile.ZipFile(archive) as bundle:
        bundle.extract(WORKBOOK, target_dir)
    workbook = openpyxl.load_workbook(target_dir / WORKBOOK, read_only=True, data_only=True)

    started = time.time()
    rows = 0
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for sheet in workbook.worksheets:
            iterator = sheet.iter_rows(values_only=True)
            next(iterator)  # header row of the sheet
            for record in iterator:
                if record is None or record[0] is None:
                    continue
                invoice, code, description, quantity, moment, price, customer, country = record[:8]
                if hasattr(moment, "strftime"):
                    moment = moment.strftime("%Y-%m-%d %H:%M:%S")
                writer.writerow(
                    [
                        invoice,
                        code,
                        str(description or "").strip(),
                        quantity,
                        moment,
                        price,
                        "" if customer is None else customer,
                        country,
                    ]
                )
                rows += 1
                if limit and rows >= limit:
                    break
                if rows % 250_000 == 0:
                    print(f"  {rows:,} rows written")
            if limit and rows >= limit:
                break
    print(f"wrote {csv_path} ({rows:,} rows) in {time.time() - started:.0f}s")
    return csv_path


def csv_to_parquet(csv_path: Path, target_dir: Path) -> Path:
    from cloudspark.config import get_settings
    from cloudspark.spark_session import build_session

    settings = get_settings()
    spark = build_session("cloudspark-dataset-prep", settings, master=settings.spark_master)
    parquet_dir = target_dir / "online_retail_ii.parquet"
    frame = (
        spark.read.option("header", "true")
        .option("inferSchema", "true")
        .csv(str(csv_path))
    )
    frame.write.mode("overwrite").parquet(str(parquet_dir))
    print(f"wrote {parquet_dir} ({frame.count():,} rows)")
    spark.stop()
    return parquet_dir


def upload(path: Path, name: str) -> None:
    from cloudspark.config import get_settings
    from cloudspark.storage import build_storage

    settings = get_settings()
    storage = build_storage(settings)
    key = f"datasets/seed/{path.name}"
    size = storage.save_file(path, key)
    print(f"uploaded {path.name} to {storage.spark_uri(key)} ({size / 1e6:.1f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "raw"))
    parser.add_argument("--parquet", action="store_true", help="also write a Parquet copy with Spark")
    parser.add_argument("--upload", action="store_true", help="upload the CSV to cloud storage")
    parser.add_argument("--limit", type=int, default=None, help="stop after N rows (for quick tests)")
    args = parser.parse_args()

    target_dir = Path(args.out)
    archive = download(target_dir)
    csv_path = workbook_to_csv(archive, target_dir, args.limit)
    if args.parquet:
        csv_to_parquet(csv_path, target_dir)
    if args.upload:
        upload(csv_path, csv_path.name)
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

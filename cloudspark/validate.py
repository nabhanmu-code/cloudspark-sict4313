"""Upload validation.

Runs in the web process before a dataset is accepted: it checks the extension
and size, parses a bounded sample with pandas and reports the basic file
information the assignment asks the service to show right after upload.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

SUPPORTED = {
    ".csv": "csv",
    ".json": "json",
    ".jsonl": "json",
    ".ndjson": "json",
    ".parquet": "parquet",
}

SAMPLE_BYTES = 2_000_000


class ValidationError(ValueError):
    """Raised when an uploaded file cannot be accepted."""


def detect_format(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValidationError(
            f"unsupported file type {suffix or '(none)'} - upload CSV, JSON or Parquet"
        )
    return SUPPORTED[suffix]


def validate(path: Path, filename: str, max_mb: int) -> dict[str, Any]:
    """Validate an uploaded file and return its basic information."""

    fmt = detect_format(filename)
    path = Path(path)
    if not path.exists():
        raise ValidationError("the uploaded file was not stored correctly")
    size = path.stat().st_size
    if size == 0:
        raise ValidationError("the uploaded file is empty")
    if size > max_mb * 1024 * 1024:
        raise ValidationError(f"the file is larger than the {max_mb} MB upload limit")

    info: dict[str, Any] = {
        "format": fmt,
        "size_bytes": size,
        "columns": [],
        "sample_rows": [],
        "rows_estimate": None,
        "delimiter": None,
    }

    if fmt == "csv":
        info.update(_inspect_csv(path))
    elif fmt == "json":
        info.update(_inspect_json(path))
    else:
        info.update(_inspect_parquet(path))
    return info



def _inspect_csv(path: Path) -> dict[str, Any]:
    # Detect the CSV delimiter from a bounded sample.
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample = handle.read(SAMPLE_BYTES)

    if not sample.strip():
        raise ValidationError("the CSV file has no rows")

    try:
        dialect = csv.Sniffer().sniff(
            sample[:100_000],
            delimiters=",;\t|"
        )
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","

    sample_rows = []
    row_count = 0

    # Read the complete file to validate every record.
    try:
        with path.open(
            "r",
            encoding="utf-8-sig",
            errors="replace",
            newline=""
        ) as handle:
            reader = csv.reader(handle, delimiter=delimiter, strict=True)

            try:
                header = next(reader)
            except StopIteration as exc:
                raise ValidationError("the CSV file has no header row") from exc

            if not header or not any(cell.strip() for cell in header):
                raise ValidationError("the CSV file has no header row")

            expected_columns = len(header)

            for row in reader:
                # Ignore completely empty lines.
                if not row:
                    continue

                if len(row) != expected_columns:
                    raise ValidationError(
                        f"invalid CSV row near line {reader.line_num}: "
                        f"expected {expected_columns} columns, found {len(row)}"
                    )

                row_count += 1

                if len(sample_rows) < 5:
                    sample_rows.append(dict(zip(header, row)))

    except csv.Error as exc:
        raise ValidationError(
            f"invalid CSV syntax near line {reader.line_num}: {exc}"
        ) from exc

    if row_count == 0:
        raise ValidationError("the CSV file has a header but no data rows")

    return {
        "columns": header,
        "sample_rows": sample_rows,
        "rows_estimate": row_count,
        "delimiter": delimiter,
    }



def _inspect_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        sample = handle.read(SAMPLE_BYTES)
    records: list[dict] = []
    stripped = sample.lstrip()
    if stripped.startswith("["):
        # newline-delimited JSON is not required: try the array form first
        try:
            parsed = json.loads(sample)
            if isinstance(parsed, list):
                records = [row for row in parsed if isinstance(row, dict)]
        except json.JSONDecodeError:
            records = []
    if not records:
        for line in sample.splitlines():
            line = line.strip().rstrip(",")
            if not line or line in {"[", "]"}:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
            if len(records) >= 5:
                break
    if not records:
        raise ValidationError("the JSON file does not contain objects (expected one object per row)")
    columns: list[str] = []
    for record in records:
        for key in record:
            if key not in columns:
                columns.append(key)
    return {"columns": columns, "sample_rows": records[:5], "rows_estimate": None}


def _inspect_parquet(path: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    try:
        parquet_file = pq.ParquetFile(str(path))
    except Exception as exc:  # noqa: BLE001 - report the parser message
        raise ValidationError(f"the file is not a readable Parquet file: {exc}") from exc
    columns = list(parquet_file.schema_arrow.names)
    table = parquet_file.read_row_group(0).slice(0, 5)
    return {
        "columns": columns,
        "sample_rows": table.to_pylist(),
        "rows_estimate": parquet_file.metadata.num_rows,
    }

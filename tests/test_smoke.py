"""Smoke tests that do not need a Spark cluster.

They cover upload validation, the registry, and the preparation operation list.
Run with:  python -m pytest tests/ -q      (or: python tests/test_smoke.py)
"""

from __future__ import annotations

import sys
import tempfile
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cloudspark.db import Database  # noqa: E402
from cloudspark.jobs.prep import DEFAULT_OPS, OP_LABELS  # noqa: E402
from cloudspark.storage import LocalStorage  # noqa: E402
from cloudspark.validate import ValidationError, validate  # noqa: E402

SAMPLE = """InvoiceNo,StockCode,Description,Quantity,InvoiceDate,UnitPrice,CustomerID,Country
536365,85123A,WHITE HANGING HEART T-LIGHT HOLDER,6,2010-12-01 08:26:00,2.55,17850,United Kingdom
536365,71053,WHITE METAL LANTERN,6,2010-12-01 08:26:00,3.39,17850,United Kingdom
536366,22633,HAND WARMER UNION JACK,6,2010-12-01 08:28:00,1.85,17850,United Kingdom
"""


def test_validate_csv():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "retail.csv"
        path.write_text(SAMPLE)
        info = validate(path, "retail.csv", 10)
        assert info["format"] == "csv"
        assert info["columns"][0] == "InvoiceNo"
        assert info["rows_estimate"] >= 2


def test_validate_rejects_unknown_extension():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "notes.docx"
        path.write_text("x")
        try:
            validate(path, "notes.docx", 10)
        except ValidationError:
            return
        raise AssertionError("expected a ValidationError")


def test_database_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        db = Database(Path(tmp) / "test.db")
        dataset = db.add_dataset(name="demo", filename="demo.csv", fmt="csv", storage_key="k", size_bytes=10)
        assert db.get_dataset(dataset["id"])["name"] == "demo"
        job = db.add_job(job_type="profile", dataset_id=dataset["id"], params={})
        db.update_job(job["id"], state="completed", duration_s=1.5, metrics={"metrics": {"rows": 3}})
        stored = db.get_job(job["id"])
        assert stored["state"] == "completed"
        assert stored["metrics"]["metrics"]["rows"] == 3
        assert db.job_counts()["completed"] == 1


def test_storage_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        storage = LocalStorage(Path(tmp))
        size = storage.save_bytes(b"a,b\n1,2\n", "datasets/x/raw.csv")
        assert size == 8
        assert storage.exists("datasets/x/raw.csv")
        assert storage.read_bytes("datasets/x/raw.csv") == b"a,b\n1,2\n"
        assert storage.spark_uri("datasets/x/raw.csv").startswith("file://")


def test_preparation_operations_defined():
    assert len(DEFAULT_OPS) >= 2
    for name in DEFAULT_OPS:
        assert name in OP_LABELS


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print(f"ok  {name}")


def test_validate_rejects_csv_row_with_missing_column():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "missing.csv"
        path.write_text("Name,Age,Country\nAli,20,Palestine\nOmar,25\n")

        with pytest.raises(ValidationError, match="expected 3 columns"):
            validate(path, "missing.csv", 10)


def test_validate_rejects_csv_row_with_extra_column():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "extra.csv"
        path.write_text("Name,Age,Country\nAli,20,Palestine\nOmar,25,Jordan,Extra\n")

        with pytest.raises(ValidationError, match="expected 3 columns"):
            validate(path, "extra.csv", 10)


def test_validate_accepts_csv_with_quoted_commas():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "quoted.csv"
        path.write_text(
            'Name,Age,Country\n'
            '"Ali, Ahmed",20,Palestine\n'
            'Omar,25,Jordan\n'
        )

        info = validate(path, "quoted.csv", 10)

        assert info["rows_estimate"] == 2
        assert info["sample_rows"][0]["Name"] == "Ali, Ahmed"


def test_validate_rejects_invalid_row_after_sample_limit():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "late_error.csv"

        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("Name,Age\n")
            for _ in range(600_000):
                handle.write("Ali,20\n")
            handle.write("Omar\n")

        with pytest.raises(ValidationError, match="expected 2 columns"):
            validate(path, "late_error.csv", 10)

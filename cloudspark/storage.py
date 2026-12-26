"""Cloud object storage abstraction."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Iterator

from .config import Settings


class Storage:
    """Interface implemented by every backend."""

    backend = "base"

    def save_file(self, local_path: Path | str, key: str) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def save_bytes(self, data: bytes, key: str) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def fetch_to(self, key: str, dest: Path | str) -> Path:  # pragma: no cover - interface
        raise NotImplementedError

    def read_bytes(self, key: str) -> bytes:  # pragma: no cover - interface
        raise NotImplementedError

    def exists(self, key: str) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def size(self, key: str) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def delete_prefix(self, prefix: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def spark_uri(self, key: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def list_keys(self, prefix: str = "") -> list[str]:  # pragma: no cover - interface
        raise NotImplementedError


class LocalStorage(Storage):
    """Filesystem backend used for development and single-machine runs."""

    backend = "local"

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _abs(self, key: str) -> Path:
        path = (self.root / key.lstrip("/")).resolve()
        if not str(path).startswith(str(self.root.resolve())):
            raise ValueError(f"key escapes storage root: {key}")
        return path

    def save_file(self, local_path, key):
        dest = self._abs(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, dest)
        return dest.stat().st_size

    def save_bytes(self, data, key):
        dest = self._abs(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return len(data)

    def fetch_to(self, key, dest):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._abs(key), dest)
        return dest

    def read_bytes(self, key):
        return self._abs(key).read_bytes()

    def exists(self, key):
        return self._abs(key).exists()

    def size(self, key):
        path = self._abs(key)
        if path.is_dir():
            return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        return path.stat().st_size if path.exists() else 0

    def delete_prefix(self, prefix):
        target = self._abs(prefix)
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists():
            target.unlink()

    def spark_uri(self, key):
        return str(self._abs(key))
    def local_path(self, key) -> Path:
        return self._abs(key)

    def list_keys(self, prefix=""):
        base = self._abs(prefix) if prefix else self.root
        if base.is_file():
            return [prefix]
        return sorted(
            str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file()
        )


class S3Storage(Storage):
    """S3-compatible object storage backend (AWS S3, MinIO, ...)."""

    backend = "s3"

    def __init__(self, settings: Settings):
        import boto3  # imported lazily so local-only installs stay light

        self.bucket = settings.s3_bucket
        self.prefix = settings.s3_prefix.strip("/")
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url or None,
            region_name=settings.s3_region,
            aws_access_key_id=settings.s3_access_key or None,
            aws_secret_access_key=settings.s3_secret_key or None,
        )

    def _full(self, key: str) -> str:
        key = key.lstrip("/")
        return f"{self.prefix}/{key}" if self.prefix else key

    def save_file(self, local_path, key):
        self.client.upload_file(str(local_path), self.bucket, self._full(key))
        return Path(local_path).stat().st_size

    def save_bytes(self, data, key):
        self.client.put_object(Bucket=self.bucket, Key=self._full(key), Body=data)
        return len(data)

    def fetch_to(self, key, dest):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, self._full(key), str(dest))
        return dest

    def read_bytes(self, key):
        response = self.client.get_object(Bucket=self.bucket, Key=self._full(key))
        return response["Body"].read()

    def exists(self, key):
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._full(key))
            return True
        except Exception:
            return False

    def size(self, key):
        try:
            return int(self.client.head_object(Bucket=self.bucket, Key=self._full(key))["ContentLength"])
        except Exception:
            return 0

    def delete_prefix(self, prefix):
        full = self._full(prefix)
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=full):
            keys = [{"Key": item["Key"]} for item in page.get("Contents", [])]
            if keys:
                self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": keys})

    def spark_uri(self, key):
        return f"s3a://{self.bucket}/{self._full(key)}"

    def list_keys(self, prefix=""):
        full = self._full(prefix)
        keys: list[str] = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=full):
            for item in page.get("Contents", []):
                key = item["Key"]
                if self.prefix and key.startswith(self.prefix + "/"):
                    key = key[len(self.prefix) + 1 :]
                keys.append(key)
        return sorted(keys)


def build_storage(settings: Settings) -> Storage:
    if settings.storage_backend == "s3":
        return S3Storage(settings)
    return LocalStorage(settings.local_storage_dir)

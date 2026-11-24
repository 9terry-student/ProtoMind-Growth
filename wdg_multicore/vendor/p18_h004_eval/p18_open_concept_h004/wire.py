"""Canonical receipts and exclusive writes shared by two processes."""
import hashlib
import json
import os
from pathlib import Path


def raw(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(raw(value)).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def lock(path, payload):
    with Path(path).open("xb") as handle:
        handle.write(raw(payload))
        handle.flush()
        os.fsync(handle.fileno())
    return file_hash(path)


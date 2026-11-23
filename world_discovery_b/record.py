"""Canonical serialization and append-only prediction custody."""
import hashlib
import json
import os


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


class Journal:
    def __init__(self, path):
        self.path = path
        self.previous = "0" * 64

    def append(self, kind, payload):
        record = {"kind": kind, "payload": payload, "previous": self.previous}
        record["sha256"] = digest(record)
        with self.path.open("ab") as target:
            target.write(canonical(record) + b"\n")
            target.flush()
            os.fsync(target.fileno())
        self.previous = record["sha256"]
        return self.previous


def verified_records(path):
    previous = "0" * 64
    with path.open("rb") as source:
        for line in source:
            record = json.loads(line)
            expected = record.pop("sha256")
            if digest(record) != expected or record["previous"] != previous:
                raise ValueError(f"broken journal chain at {previous}")
            record["sha256"] = expected
            previous = expected
            yield record

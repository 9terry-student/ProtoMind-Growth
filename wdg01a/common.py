"""Canonical records for the development-only WDG lane."""
import hashlib
import json


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def code_identity(files):
    return digest({name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for name, path in files.items()})


def check(condition, message):
    if not condition:
        raise ValueError(message)

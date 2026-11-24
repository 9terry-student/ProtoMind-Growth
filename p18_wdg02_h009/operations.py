"""Durable development evidence and recovery primitives."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

from p18_wdg02_h009.evaluator import PrivateEvaluatorClient

_current_attempt: Path | None = None


def set_attempt(path: Path) -> None:
    global _current_attempt
    _current_attempt = path


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(json_bytes(value)).hexdigest()


def atomic_json(path: Path, value) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(json_bytes(value) + b"\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    Path(tmp.name).replace(path)


def record(event: str, data, *, durable: bool = False) -> None:
    if _current_attempt is None:
        return
    row = {"event": event, "pid": os.getpid(), "data": data,
           "time_utc": datetime.now(timezone.utc).isoformat()}
    with (_current_attempt / "EXCHANGE.jsonl").open("ab") as file:
        file.write(json_bytes(row) + b"\n")
        if durable:
            file.flush()
            os.fsync(file.fileno())


def checkpoint(label: str, state) -> None:
    if _current_attempt is not None:
        atomic_json(_current_attempt / f"{label}.checkpoint.json", state)
        record("checkpoint", {"label": label, "sha256": digest(state)}, durable=True)


class JournaledEvaluator(PrivateEvaluatorClient):
    def call(self, payload):
        operation = payload["op"]
        locked = "_score" in operation or operation == "fm_query_d"
        request_sha = digest(payload)
        record("prediction_lock" if locked else "request",
               {"sha256": request_sha, "payload": payload}, durable=locked)
        result = super().call(payload)
        record("response", {"request_sha256": request_sha, "payload": result})
        return result

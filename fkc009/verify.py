"""Verify FKC-009 archive integrity and independently reproduce both readouts."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .cross_stream import readout as cross_stream
from .readout import readout
from .trial import PHASE


def equal(observed, expected, name):
    if json.loads(json.dumps(observed)) != expected:
        raise ValueError(f"Readout mismatch for {name}")
    print(f"Verified {name}", flush=True)


def verify():
    root = PHASE / "results"
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid SHA-256 for {name}")
    print("Verified SHA-256 checksums", flush=True)
    with TemporaryDirectory() as out, ZipFile(root / "e1_learner_raw.zip") as z:
        if set(z.namelist()) != {f"learner/s{i}.json" for i in range(3)} or z.testzip() is not None:
            raise ValueError("Invalid learner archive")
        z.extractall(out)
        rows = Path(out) / "learner"
        computed = readout(rows)
        expected = json.loads((root / "e1_summary.json").read_bytes())
        for row in (computed, expected):
            del row["assessment_cpu_ns"]
        equal(computed, expected, "E1 live development")
        observed = cross_stream(rows)
        expected = json.loads((root / "d1_cross_stream.json").read_bytes())
        for row in observed["rows"] + expected["rows"]:
            del row["replay_cpu_ns"]
            del row["assessment_cpu_ns"]
        equal(observed, expected, "D1 cross-stream evidence")


if __name__ == "__main__":
    verify()

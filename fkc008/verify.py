"""Verify phase archives and regenerate independent scientific readouts."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .capacity import compare
from .readout import readout
from .stall import REG, stall
from .trajectory import PHASE


RESULTS = PHASE / "results"


def load(name):
    return json.loads((RESULTS / name).read_bytes())


def equal(observed, expected, name):
    if json.loads(json.dumps(observed)) != expected:
        raise ValueError(f"Semantic readout mismatch for {name}")
    print(f"Verified {name}", flush=True)


def verify():
    for line in (RESULTS / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if sha256((RESULTS / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
    print("Verified artifact checksums", flush=True)
    archive = RESULTS / "e1_learner_raw.zip"
    with TemporaryDirectory() as temp, ZipFile(archive) as z:
        if set(z.namelist()) != {f"development/s{i}.json" for i in range(3)} or z.testzip() is not None:
            raise ValueError("Invalid developmental ZIP")
        z.extractall(temp)
        observed = readout(Path(temp) / "development")
    expected = load("e1_summary.json")
    for row in (observed, expected):
        del row["assessment_cpu_ns"]
    equal(observed, expected, "E1 trajectory")

    # The original diagnostic exhausted the supported lists on the recorded host.
    # Recompute all of them without relying on a second host's deadline.
    cfg = json.loads(REG.read_bytes())
    cfg["cpu_ceiling_per_seed_ns"] = 1 << 60
    expected = load("d1_stall.json")["rows"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        observed = list(pool.map(stall, range(3), [archive]*3, [cfg]*3))
    for row in observed + expected:
        del row["replay_cpu_ns"]
        del row["assessment_cpu_ns"]
    equal(observed, expected, "D1 stall replay")
    observed = compare(archive, RESULTS / "d1_stall.json")["rows"]
    expected = load("d2_capacity.json")["rows"]
    for row in observed + expected:
        del row["assessment_cpu_ns"]
    equal(observed, expected, "D2 capacity audit")


if __name__ == "__main__":
    verify()
